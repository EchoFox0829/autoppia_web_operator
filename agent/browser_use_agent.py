import json
import base64
import asyncio
import logging
from typing import Tuple, Optional
from dotenv import load_dotenv
from pathlib import Path
from pydantic import BaseModel, Field, model_validator

from browser_use import Agent, ChatOpenAI, Tools, BrowserSession, BrowserProfile
from browser_use.agent.views import AgentState, ActionResult
from browser_use.agent.gif import create_history_gif
from browser_use.browser.events import GoBackEvent, GoForwardEvent
from browser_use.browser.session import CDPSession
from browser_use.dom.views import DOMRect, EnhancedDOMTreeNode

from base_agent import BaseAgent
from autoppia_iwa_module.autoppia_iwa.src.web_analysis.application.web_analysis_pipeline import WebAnalysisPipeline
from autoppia_iwa_module.autoppia_iwa.src.di_container import DIContainer

load_dotenv()
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

all_default_tools = [
    'search',
    'navigate',
    'go_back',
    'wait',
    'click',
    'input',
    'upload_file',
    'switch',
    'close',
    # 'extract',
    'scroll',
    'send_keys',
    'find_text',
    'screenshot',
    'dropdown_options',
    'select_dropdown',
    # 'write_file',
    # 'replace_file',
    # 'read_file',
    # 'evaluate',
]

tools = Tools(exclude_actions=all_default_tools)


# Parameter models matching your custom actions
class AnalyzeParams(BaseModel):
    url: Optional[str] = Field(None, description="URL to analyze. If None, uses current page URL.")
    enable_crawl: bool = Field(True, description="If true, crawl the domain starting from the URL.")
    get_analysis_from_cache: bool = Field(True, description="Use cached analysis if available.")
    save_results_in_db: bool = Field(False, description="Attempt to save results in DB if configured.")
    max_depth: Optional[int] = Field(None, description="Optional crawl depth override.")

class MouseParams(BaseModel): #
    index: int = Field(ge=1, description='from browser_state')

    @model_validator(mode="before")
    @classmethod
    def validate_params(cls, values):
        index = values.get("index")
        assert index != 0, (
            'Cannot click on element with index 0. If there are no interactive elements use scroll_action(), wait_action(), analyze_action(), etc. to troubleshoot'
        )

        return values

class NavigateParams(BaseModel): #
    url: Optional[str] = Field(None, description="The URL to navigate to. Required unless go_back or go_forward is true.")
    go_back: bool = Field(False, description="If true, navigates to the previous page in history.")
    go_forward: bool = Field(False, description="If true, navigates to the next page in history.")

    @model_validator(mode="before")
    @classmethod
    def validate_navigation(cls, values):
        url = values.get("url")
        go_back = values.get("go_back", False)
        go_forward = values.get("go_forward", False)
        # Ensure exactly one navigation method is specified
        if sum([bool(url), go_back, go_forward]) != 1:
            raise ValueError("NavigateAction requires exactly one of 'url', 'go_back=True', or 'go_forward=True'.")
        return values

class TypeParams(BaseModel): #
    index: int = Field(ge=0, description='from browser_state')
    text: str = Field(..., description="The text to type into the element.")

class ScrollParams(BaseModel): #
    value: str | int | None = Field(
        None,
        description=(
            "Scroll amount or target. "
            "If int: scroll by that many px in the chosen direction. "
            "If None: scroll by viewport size in the chosen direction. "
            "If str: one of {'top','bottom','left','right','max','start','end'} or text to scroll into view."
        ),
    )
    up: bool = Field(False, description="Scroll vertically up.")
    down: bool = Field(False, description="Scroll vertically down.")
    left: bool = Field(False, description="Scroll horizontally left.")
    right: bool = Field(False, description="Scroll horizontally right.")

    @model_validator(mode="before")
    @classmethod
    def _validate_directions(cls, values):
        up = bool(values.get("up", False))
        down = bool(values.get("down", False))
        left = bool(values.get("left", False))
        right = bool(values.get("right", False))
        value = values.get("value", None)

        dir_count = sum([up, down, left, right])

        # If value is int or None, require exactly one direction flag.
        if isinstance(value, int | type(None)) and dir_count != 1:
            raise ValueError("ScrollAction requires exactly one of up/down/left/right when 'value' is int or None.")
        # If value is a str keyword, we can infer direction. If it's arbitrary text, no flags are needed.
        return values

class WaitParams(BaseModel): #
    time_seconds: float = Field(3.0, description="Duration in seconds to wait.")


class DragDropParams(BaseModel): #
    source_index: int = Field(ge=0, description="Start element's index from browser_state")
    target_index: int = Field(ge=0, description="Target element's index from browser_state")
    # source_xpath: str = Field(..., alias="sourceXPath", description="XPath for the source element.")
    # target_xpath: str = Field(..., alias="targetXPath", description="XPath for the target element.")

class LeftClickDragParams(BaseModel): #
    # Start point
    # xpath: str | None = Field(None, description="XPath for the start element. If omitted, x/y must be provided.")
    source_index: int = Field(ge=0, description="Start element's index from browser_state. If omitted, x/y must be provided.")
    x: int | None = Field(None, description="Start X coordinate.")
    y: int | None = Field(None, description="Start Y coordinate.")
    # Target point
    # targetXpath: str | None = Field(None, description="XPath for the target element. If omitted, targetX/targetY must be provided.")
    target_index: int = Field(ge=0, description="Target element's index from browser_state. If omitted, targetX/targetY must be provided.")
    targetX: int | None = Field(None, description="Target X coordinate.")
    targetY: int | None = Field(None, description="Target Y coordinate.")
    steps: int = Field(1, description="Number of intermediate mouse move steps during the drag.")
    
    @model_validator(mode="before")
    @classmethod
    def _validate_points(cls, values):
        # Validate start
        has_start_xpath = values.get("xpath") is not None
        has_start_xy = values.get("x") is not None and values.get("y") is not None
        if not (has_start_xpath or has_start_xy):
            raise ValueError("Provide a 'xpath' for the start element or both 'x' and 'y'.")

        # Validate target
        has_target_xpath = values.get("targetXpath") is not None
        has_target_xy = values.get("targetX") is not None and values.get("targetY") is not None
        if not (has_target_xpath or has_target_xy):
            raise ValueError("Provide a 'targetXpath' for the target element or both 'targetX' and 'targetY'.")

        steps = values.get("steps", 1)
        try:
            steps = int(steps)
        except Exception:
            steps = 1
        values["steps"] = max(1, steps)
        return values

class ScreenshotParams(BaseModel): #
    file_path: str = Field(default="", description="The file path where the screenshot should be saved.")
    full_page: bool = Field(False, description="Whether to capture the full scrollable page.")

class KeyParams(BaseModel): #
    keys: str = Field(..., description="The key or key combination to press (e.g., 'Enter', 'Control+C', 'ArrowDown'). See Playwright docs for key names.")

class HoldKeyParams(BaseModel): #
    key: str = Field(..., description="Keyboard key to hold/release. Use Playwright key names.")
    duration_ms: int | float | None = Field(None, description="Optional duration in ms to hold before releasing.")
    release: bool = Field(False, description="If true, only releases the key instead of pressing it.")

class SelectParams(BaseModel): #
    # xpath: str = Field(..., description="XPath for the element used to locate the target element for the action. This is mandatory.")
    index: int = Field(ge=0, description='from browser_state')
    value: str = Field(..., description="The value, label, or index of the option to select.")

class GetDropdownParams(BaseModel): #
    # xpath: str = Field(..., description="XPath for the element used to locate the target element for the action. This is mandatory.")
    index: int = Field(ge=0, description='from browser_state')

class SelectDropdownParams(BaseModel): #
    index: int = Field(ge=0, description='from browser_state')
    # xpath: str = Field(..., description="XPath for the element used to locate the target element for the action. This is mandatory.")
    text: str = Field(..., description="The exact visible text of the option to select.")
    timeout_ms: int = Field(1000, description="Maximum time in milliseconds to wait for the element and option.")

class AssertParams(BaseModel): #
    text_to_assert: str = Field(..., description="The text content to check for existence on the page.")


# -----------------------------
# CDP helper utilities (browser-use typed calls)
# -----------------------------

async def get_cdp_session(browser_session: BrowserSession):
    """Get the focused CDP session without changing focus/new sockets."""
    # return await browser_session.get_or_create_cdp_session(target_id=None, focus=False, new_socket=False)
    return await browser_session.get_or_create_cdp_session()


async def element_center_xy(absolute_position: DOMRect) -> tuple[int, int]:
    if absolute_position:
        x = int(absolute_position.x + absolute_position.width / 2)
        y = int(absolute_position.y + absolute_position.height / 2)
    else:
        raise ValueError("Absolute position is required")
    return x, y


async def mouse_move(cdp_session: CDPSession, x: int, y: int) -> None:
    await cdp_session.cdp_client.send.Input.dispatchMouseEvent(
        params={'type': 'mouseMoved', 'x': x, 'y': y, 'modifiers': 0},
        session_id=cdp_session.session_id,
    )


async def mouse_click(cdp_session: CDPSession, x: int, y: int, button: str = 'left', click_count: int = 1) -> None:
    for i in range(1, max(1, int(click_count)) + 1):
        await cdp_session.cdp_client.send.Input.dispatchMouseEvent(
            params={'type': 'mousePressed', 'x': x, 'y': y, 'button': button, 'clickCount': i, 'modifiers': 0},
            session_id=cdp_session.session_id,
        )
        await cdp_session.cdp_client.send.Input.dispatchMouseEvent(
            params={'type': 'mouseReleased', 'x': x, 'y': y, 'button': button, 'clickCount': i, 'modifiers': 0},
            session_id=cdp_session.session_id,
        )


async def mouse_wheel(cdp_session: CDPSession, x: int, y: int, delta_x: int = 0, delta_y: int = 0) -> None:
    await cdp_session.cdp_client.send.Input.dispatchMouseEvent(
        params={'type': 'mouseWheel', 'x': x, 'y': y, 'deltaX': delta_x, 'deltaY': delta_y, 'modifiers': 0},
        session_id=cdp_session.session_id,
    )


async def key_event(
    cdp_session: CDPSession,
    type_: str,
    key: str,
    *,
    code: str | None = None,
    key_code: int | None = None,
    modifiers: int = 0,
    text: str | None = None,
) -> None:
    params: dict = {'type': type_, 'key': key, 'code': code or key, 'modifiers': modifiers}
    if key_code is not None:
        params['keyCode'] = key_code
    if text is not None:
        params['text'] = text
    await cdp_session.cdp_client.send.Input.dispatchKeyEvent(params=params, session_id=cdp_session.session_id)


def modifiers_from_combo(keys: list[str]) -> tuple[int, str]:
    mod = 0
    for k in keys[:-1]:
        k = k.lower()
        if k == 'alt':
            mod |= 1
        elif k in ('control', 'ctrl'):
            mod |= 2
        elif k in ('meta', 'cmd', 'command', 'win'):
            mod |= 4
        elif k == 'shift':
            mod |= 8
    return mod, keys[-1]



@tools.registry.action(
    description="Analyzes a web page or domain using WebAnalysisPipeline. Crawls and extracts structured information. Returns domain analysis summary with status, URLs found, and total time. Use when page structure analysis is needed.",
    param_model=AnalyzeParams,
)
async def analyze_action(params: AnalyzeParams, browser_session: BrowserSession) -> ActionResult:
    try:
        url = params.url
        if not url:
            try:
                url = await browser_session.get_current_page_url()
            except Exception:
                url = None
        if not url:
            return ActionResult(error="AnalyzeAction failed: no URL provided and current page URL unavailable")

        try:
            llm_service = DIContainer._get_llm_service()
        except Exception as e:
            return ActionResult(error=f"AnalyzeAction failed: LLM service unavailable: {e}")

        pipeline = WebAnalysisPipeline(start_url=url, llm_service=llm_service)
        if params.max_depth is not None:
            try:
                pipeline.web_crawler.config.max_depth = int(params.max_depth)
            except Exception:
                pass

        result = await pipeline.analyze(
            save_results_in_db=bool(params.save_results_in_db),
            get_analysis_from_cache=bool(params.get_analysis_from_cache),
            enable_crawl=bool(params.enable_crawl),
        )

        summary = {
            "domain": result.domain,
            "start_url": result.start_url,
            "status": result.status,
            "total_time": result.total_time,
            "num_urls": len(result.urls or []),
        }

        extracted = json.dumps(summary, ensure_ascii=False)
        memory = f"Analyzed {url}"
        return ActionResult(extracted_content=extracted, long_term_memory=memory, success=True)
    except Exception as e:
        return ActionResult(error=f"AnalyzeAction failed: {e}")


@tools.registry.action(
    description="Navigates browser using CDP. Provide url to navigate to a page, or set go_back/go_forward=True for history navigation. Exactly one parameter required.",
    param_model=NavigateParams,
)
async def navigate_action(params: NavigateParams, browser_session: BrowserSession) -> ActionResult:
    cdp = await get_cdp_session(browser_session)
    if params.url:
        await cdp.cdp_client.send.Page.navigate(params={'url': params.url}, session_id=cdp.session_id)
        # event = browser_session.event_bus.dispatch(NavigateToUrlEvent(url=params.url))
        # await event
        # await event.event_result(raise_if_any=True, raise_if_none=False)
        memory = f'Navigated to {params.url}'
        msg = f'🔗 {memory}'

        return ActionResult(extracted_content=msg, long_term_memory=memory)
    if params.go_back:
        await browser_session.event_bus.dispatch(GoBackEvent())
        memory = 'Navigated back'
        msg = f'🔙  {memory}'

        return ActionResult(extracted_content=msg, long_term_memory=memory)
    if params.go_forward:
        await browser_session.event_bus.dispatch(GoForwardEvent())
        memory = 'Navigated forward'
        msg = f'🔜 {memory}'

        return ActionResult(extracted_content=msg, long_term_memory=memory)
    return ActionResult(error='Invalid NavigateAction parameters')


@tools.registry.action(
    description="Left-clicks element at index using CDP mouse events. Resolves index from browser_state to get coordinates, moves mouse to center, then clicks. Use for buttons, links, checkboxes.",
    param_model=MouseParams,
)
async def click_action(params: MouseParams, browser_session: BrowserSession) -> ActionResult:
    cdp = await get_cdp_session(browser_session)
    node: EnhancedDOMTreeNode = await browser_session.get_element_by_index(params.index)
    if node is None:
        raise ValueError(f'Element index {params.index} not found in browser state')

    xpath: str = node.xpath
    absolute_position: DOMRect = node.absolute_position
    if absolute_position:
        x, y = await element_center_xy(absolute_position)

    await mouse_move(cdp, x, y)
    await mouse_click(cdp, x, y, button='left', click_count=1)
    memory = f"Executed ClickAction at ({x},{y}) on element {xpath}"
    msg = f'🖱️ {memory}'

    return ActionResult(extracted_content=msg, long_term_memory=memory)


@tools.registry.action(
    description="Double-clicks element at index using CDP. Resolves element, moves mouse to center, performs double-click. Use for text selection or double-click UI elements.",
    param_model=MouseParams,
)
async def double_click_action(params: MouseParams, browser_session: BrowserSession) -> ActionResult:
    cdp = await get_cdp_session(browser_session)
    node: EnhancedDOMTreeNode = await browser_session.get_element_by_index(params.index)
    if node is None:
        raise ValueError(f'Element index {params.index} not found in browser state')

    xpath: str = node.xpath
    absolute_position: DOMRect = node.absolute_position
    if absolute_position:
        x, y = await element_center_xy(absolute_position)

    await mouse_move(cdp, x, y)
    await mouse_click(cdp, x, y, button='left', click_count=2)
    memory = f"Executed DoubleClickAction at ({x},{y}) on element {xpath}"
    msg = f'🖱️ {memory}'

    return ActionResult(extracted_content=msg, long_term_memory=memory)


@tools.registry.action(
    description="Right-clicks element at index using CDP. Opens context menu. Resolves element, moves mouse, dispatches right-click event.",
    param_model=MouseParams,
)
async def right_click_action(params: MouseParams, browser_session: BrowserSession) -> ActionResult:
    cdp = await get_cdp_session(browser_session)
    node: EnhancedDOMTreeNode = await browser_session.get_element_by_index(params.index)
    if node is None:
        raise ValueError(f'Element index {params.index} not found in browser state')

    xpath: str = node.xpath
    absolute_position: DOMRect = node.absolute_position
    if absolute_position:
        x, y = await element_center_xy(absolute_position)

    await mouse_move(cdp, x, y)
    await mouse_click(cdp, x, y, button='right', click_count=1)
    memory = f"Executed RightClickAction at ({x},{y}) on element {xpath}"
    msg = f'🖱️ {memory}'

    return ActionResult(extracted_content=msg, long_term_memory=memory)


@tools.registry.action(
    description="Middle-clicks element at index using CDP. Resolves element, moves mouse to center, dispatches middle button click. Use to open links in new tab.",
    param_model=MouseParams,
)
async def middle_click_action(params: MouseParams, browser_session: BrowserSession) -> ActionResult:
    cdp = await get_cdp_session(browser_session)
    node: EnhancedDOMTreeNode = await browser_session.get_element_by_index(params.index)
    if node is None:
        raise ValueError(f'Element index {params.index} not found in browser state')

    xpath: str = node.xpath
    absolute_position: DOMRect = node.absolute_position
    if absolute_position:
        x, y = await element_center_xy(absolute_position)

    await mouse_move(cdp, x, y)
    await mouse_click(cdp, x, y, button='middle', click_count=1)
    memory = f"Executed MiddleClickAction at ({x},{y}) on element {xpath}"
    msg = f'🖱️ {memory}'

    return ActionResult(extracted_content=msg, long_term_memory=memory)


@tools.registry.action(
    description="Triple-clicks element at index via CDP. Performs 3 rapid clicks for text selection. Resolves element, moves mouse, dispatches clickCount=3.",
    param_model=MouseParams,
)
async def triple_click_action(params: MouseParams, browser_session: BrowserSession) -> ActionResult:
    cdp = await get_cdp_session(browser_session)
    node: EnhancedDOMTreeNode = await browser_session.get_element_by_index(params.index)
    if node is None:
        raise ValueError(f'Element index {params.index} not found in browser state')

    xpath: str = node.xpath
    absolute_position: DOMRect = node.absolute_position
    if absolute_position:
        x, y = await element_center_xy(absolute_position)

    await mouse_move(cdp, x, y)
    await mouse_click(cdp, x, y, button='left', click_count=3)
    memory = f"Executed TripleClickAction at ({x},{y}) on element {xpath}"
    msg = f'🖱️ {memory}'

    return ActionResult(extracted_content=msg, long_term_memory=memory)


@tools.registry.action(
    description="Presses left mouse button down (without releasing) at element index. Resolves element, moves mouse, dispatches mousePressed via CDP. Use with mouse_up_action for custom drag sequences.",
    param_model=MouseParams,
)
async def mouse_down_action(params: MouseParams, browser_session: BrowserSession) -> ActionResult:
    cdp = await get_cdp_session(browser_session)
    node: EnhancedDOMTreeNode = await browser_session.get_element_by_index(params.index)
    if node is None:
        raise ValueError(f'Element index {params.index} not found in browser state')

    xpath: str = node.xpath
    absolute_position: DOMRect = node.absolute_position
    if absolute_position:
        x, y = await element_center_xy(absolute_position)

    await mouse_move(cdp, x, y)
    await cdp.cdp_client.send.Input.dispatchMouseEvent(
        params={'type': 'mousePressed', 'x': x, 'y': y, 'button': 'left', 'clickCount': 1, 'modifiers': 0},
        session_id=cdp.session_id,
    )
    memory = f"Executed MouseDownAction at ({x},{y}) on element {xpath}"
    msg = f'🖱️ {memory}'

    return ActionResult(extracted_content=msg, long_term_memory=memory)


@tools.registry.action(
    description="Releases left mouse button at element index. Resolves element, moves mouse, dispatches mouseReleased via CDP. Pair with mouse_down_action for custom drag.",
    param_model=MouseParams,
)
async def mouse_up_action(params: MouseParams, browser_session: BrowserSession) -> ActionResult:
    cdp = await get_cdp_session(browser_session)
    node: EnhancedDOMTreeNode = await browser_session.get_element_by_index(params.index)
    if node is None:
        raise ValueError(f'Element index {params.index} not found in browser state')

    xpath: str = node.xpath
    absolute_position: DOMRect = node.absolute_position
    if absolute_position:
        x, y = await element_center_xy(absolute_position)

    await mouse_move(cdp, x, y)
    await cdp.cdp_client.send.Input.dispatchMouseEvent(
        params={'type': 'mouseReleased', 'x': x, 'y': y, 'button': 'left', 'clickCount': 1, 'modifiers': 0},
        session_id=cdp.session_id,
    )
    memory = f"Executed MouseUpAction at ({x},{y}) on element {xpath}"
    msg = f'🖱️ {memory}'

    return ActionResult(extracted_content=msg, long_term_memory=memory)


@tools.registry.action(
    description="Moves mouse to element center at index without clicking. Resolves element from browser_state, dispatches mouseMoved via CDP. Use for hover preparation or custom sequences.",
    param_model=MouseParams,
)
async def mouse_move_action(params: MouseParams, browser_session: BrowserSession) -> ActionResult:
    cdp = await get_cdp_session(browser_session)
    node: EnhancedDOMTreeNode = await browser_session.get_element_by_index(params.index)
    if node is None:
        raise ValueError(f'Element index {params.index} not found in browser state')

    xpath: str = node.xpath
    absolute_position: DOMRect = node.absolute_position
    if absolute_position:
        x, y = await element_center_xy(absolute_position)

    await mouse_move(cdp, x, y)
    memory = f"Executed MouseMoveAction to ({x},{y}) on element {xpath}"
    msg = f'🖱️ {memory}'

    return ActionResult(extracted_content=msg, long_term_memory=memory)


@tools.registry.action(
    description="Types text into input/textarea at index. Resolves element via browser_state, clicks to focus, clears field (Ctrl+A + Backspace), then types each character using CDP keyboard events.",
    param_model=TypeParams,
)
async def type_action(params: TypeParams, browser_session: BrowserSession) -> ActionResult:
    cdp = await get_cdp_session(browser_session)
    node: EnhancedDOMTreeNode = await browser_session.get_element_by_index(params.index)
    if node is None:
        raise ValueError(f'Element index {params.index} not found in browser state')

    xpath: str = node.xpath
    absolute_position: DOMRect = node.absolute_position
    if absolute_position:
        x, y = await element_center_xy(absolute_position)

    await mouse_move(cdp, x, y)
    await mouse_click(cdp, x, y, button='left', click_count=1)

    # === CLEAR FIELD FIRST ===
    # Ctrl+A (select all) + Backspace
    await key_event(cdp, 'keyDown', 'a', code='KeyA', modifiers=2)
    await key_event(cdp, 'keyUp', 'a', code='KeyA', modifiers=2)
    await asyncio.sleep(0.05)

    await key_event(cdp, 'keyDown', 'Backspace', code='Backspace')
    await key_event(cdp, 'keyUp', 'Backspace', code='Backspace')
    await asyncio.sleep(0.05)
    # === END CLEAR ===

    for ch in params.text:
        await key_event(cdp, 'keyDown', ch, text=ch)
        await key_event(cdp, 'keyUp', ch, text=ch)

    memory = f"Typed '{params.text}' into element {xpath}"
    msg = f'💬 {memory}'

    return ActionResult(extracted_content=msg, long_term_memory=memory)


@tools.registry.action(
    description="Selects dropdown option at index by value/label/index. Resolves select element from browser_state, matches option by value, text (case-insensitive), or numeric index. Scrolls into view, sets selectedIndex, dispatches change event via CDP.",
    param_model=SelectParams,
)
async def select_action(params: SelectParams, browser_session: BrowserSession) -> ActionResult:
    try:
        cdp = await get_cdp_session(browser_session)
        node: EnhancedDOMTreeNode = await browser_session.get_element_by_index(params.index)
        if node is None:
            raise ValueError(f"Element index {params.index} not found in browser state")

        xpath: str = node.xpath
        expr = (
            "(() => {\n"
            f"  let xp = {json.dumps(xpath)};\n"
            "  try { if (!(xp.startsWith('/') || xp.startsWith('//'))) xp = '/' + xp; } catch(e) {}\n"
            "  function byXPath(x) {\n"
            "    try { return document.evaluate(x, document, null, XPathResult.FIRST_ORDERED_NODE_TYPE, null).singleNodeValue; } catch(e) { return null; }\n"
            "  }\n"
            "  let el = byXPath(xp);\n"
            "  if (!el) return { success:false, error:'Element not found by xpath' };\n"
            "  if (!el.tagName || el.tagName.toLowerCase() !== 'select') {\n"
            "    let cur = el;\n"
            "    while (cur && cur.tagName && cur.tagName.toLowerCase() !== 'select') cur = cur.parentElement;\n"
            "    if (cur) el = cur;\n"
            "  }\n"
            "  if (!el || !el.tagName || el.tagName.toLowerCase() !== 'select') { return { success:false, error:'Resolved element is not a select' }; }\n"
            f"  const target = {json.dumps(params.value)};\n"
            "  const opts = Array.from(el.options);\n"
            "  let found = opts.find(o => o.value === target) || opts.find(o => o.text.trim() === target) || null;\n"
            "  if (!found) {\n"
            "    const lower = String(target).toLowerCase();\n"
            "    found = opts.find(o => o.text.trim().toLowerCase() === lower);\n"
            "  }\n"
            "  if (!found && /^\\d+$/.test(String(target))) {\n"
            "    const idx = parseInt(String(target), 10);\n"
            "    if (!Number.isNaN(idx) && opts[idx]) found = opts[idx];\n"
            "  }\n"
            "  if (!found) { return { success:false, error:'Option not found' }; }\n"
            "  try { el.scrollIntoView({ block:'center', inline:'center' }); } catch(e) {}\n"
            "  el.selectedIndex = found.index; el.dispatchEvent(new Event('change', { bubbles: true }));\n"
            "  return { success:true, selectedIndex: found.index, selectedText: found.text };\n"
            "})()"
        )
        result = await cdp.cdp_client.send.Runtime.evaluate(
            params={ 'expression': expr, 'returnByValue': True },
            session_id=cdp.session_id
        )
        val = (result.get('result') or {}).get('value') or {}
        if not val.get('success'):
            return ActionResult(error=f"SelectAction failed: {val.get('error','Unknown error')}")

        return ActionResult(extracted_content=f"Selected option: {val.get('selectedText')}")
    except Exception as e:
        return ActionResult(error=f"SelectAction failed: {e}")


@tools.registry.action(description="Hovers mouse over element at index. Resolves element from browser_state, moves mouse to center using CDP mouseMoved event. Use to trigger hover effects.")
async def hover_action(params: MouseParams, browser_session: BrowserSession) -> ActionResult:
    cdp = await get_cdp_session(browser_session)
    node: EnhancedDOMTreeNode = await browser_session.get_element_by_index(params.index)
    if node is None:
        raise ValueError(f'Element index {params.index} not found in browser state')

    xpath: str = node.xpath
    absolute_position: DOMRect = node.absolute_position
    if absolute_position:
        x, y = await element_center_xy(absolute_position)

    await mouse_move(cdp, x, y)
    memory = f"Hovered at ({x},{y}) on element {xpath}"
    msg = f'🖱️ {memory}'
    return ActionResult(extracted_content=msg, long_term_memory=memory)


@tools.registry.action(
    description="Pauses execution for time_seconds. Use when page needs time to load/render content or animations to complete.",
    param_model=WaitParams,
)
async def wait_action(params: WaitParams) -> ActionResult:
    await asyncio.sleep(params.time_seconds)
    memory = f"Waited for {params.time_seconds} seconds"
    msg = f'🕒 {memory}'
    return ActionResult(extracted_content=msg, long_term_memory=memory)


@tools.registry.action(
    description="Scrolls page using CDP Runtime.evaluate. Supports: (1) value='top'/'bottom'/'left'/'right' for edge scrolling, (2) value=text_string to scroll element containing text into view, (3) value=int with up/down/left/right for pixel scrolling, (4) value=None with direction flag for viewport-sized scroll. Keyboard fallback if JS fails.",
    param_model=ScrollParams,
)
async def scroll_action(params: ScrollParams, browser_session: BrowserSession) -> ActionResult:
    cdp = await get_cdp_session(browser_session)

    async def _eval_js(expression: str, return_by_value: bool = True):
        result = await cdp.cdp_client.send.Runtime.evaluate(
            params={
                'expression': expression,
                'returnByValue': return_by_value,
            },
            session_id=cdp.session_id,
        )
        return (result.get('result') or {}).get('value')

    async def _scroll_by_value(dx: int, dy: int) -> None:
        await _eval_js(f"window.scrollBy({int(dx)}, {int(dy)});")

    async def _scroll_to_edge(axis: str, end: str) -> None:
        # axis in {'x','y'}, end in {'start','end'}
        script = (
            "(({axis, end}) => {\n"
            "  const el = document.scrollingElement || document.documentElement;\n"
            "  if (axis === 'y') {\n"
            "    if (end === 'start') el.scrollTop = 0;\n"
            "    else el.scrollTop = Math.max(0, el.scrollHeight - el.clientHeight);\n"
            "  } else {\n"
            "    if (end === 'start') el.scrollLeft = 0;\n"
            "    else el.scrollLeft = Math.max(0, el.scrollWidth - el.clientWidth);\n"
            "  }\n"
            f"}})({{axis: {json.dumps('y') if False else 'axis'}, end: {json.dumps('start') if False else 'end'}}});"
        )
        # Interpolate safely by passing through JSON once more
        script = script.replace("'axis'", json.dumps(axis)).replace("'end'", json.dumps(end))
        await _eval_js(script)

    async def _scroll_to_text(text: str) -> bool:
        expr = (
            "(() => {\n"
            f"  const t = {json.dumps(text)}.toLowerCase();\n"
            "  const it = document.evaluate('//*', document, null, XPathResult.UNORDERED_NODE_ITERATOR_TYPE, null);\n"
            "  let n;\n"
            "  while (n = it.iterateNext()) {\n"
            "    const s = (n.innerText || n.textContent || '').toLowerCase();\n"
            "    if (s.includes(t)) {\n"
            "      try { n.scrollIntoView({ block: 'center', inline: 'center' }); } catch(e) {}\n"
            "      return true;\n"
            "    }\n"
            "  }\n"
            "  return false;\n"
            "})()"
        )
        val = await _eval_js(expr)
        return bool(val)

    # Directive string handling
    if isinstance(params.value, str):
        v = params.value.strip().lower()
        if v in {"top", "start"}:
            await _scroll_to_edge(axis='y', end='start')
            memory = f"Scrolled to top"
            msg = f'📜 {memory}'
            return ActionResult(extracted_content=msg, long_term_memory=memory)
        if v in {"bottom", "max", "end"}:
            await _scroll_to_edge(axis='y', end='end')
            memory = f"Scrolled to bottom"
            msg = f'📜 {memory}'
            return ActionResult(extracted_content=msg, long_term_memory=memory)
        if v == 'left':
            await _scroll_to_edge(axis='x', end='start')
            memory = f"Scrolled to left edge"
            msg = f'📜 {memory}'
            return ActionResult(extracted_content=msg, long_term_memory=memory)
        if v == 'right':
            await _scroll_to_edge(axis='x', end='end')
            memory = f"Scrolled to right edge"
            msg = f'📜 {memory}'
            return ActionResult(extracted_content=msg, long_term_memory=memory)
        # Otherwise treat as text
        found = await _scroll_to_text(params.value)
        if not found:
            return ActionResult(error=f"ScrollAction failed: text not found: {params.value}")

        memory = f"Scrolled to text: {params.value}"
        msg = f'📜 {memory}'
        return ActionResult(extracted_content=msg, long_term_memory=memory)

    # Numeric or viewport-based scrolling
    dx = dy = 0
    try:
        axis = 'y' if (params.up or params.down) else 'x'
        positive = params.down or params.right
        sign = 1 if positive else -1

        if isinstance(params.value, int):
            amount = abs(params.value)
        else:
            inner_expr = "window.innerHeight" if axis == 'y' else "window.innerWidth"
            inner = await _eval_js(inner_expr)
            amount = int(inner) if inner else 600

        dx, dy = ((sign * amount), 0) if axis == 'x' else (0, (sign * amount))
        await _scroll_by_value(dx=dx, dy=dy)
        memory = f"Scrolled dx={dx}, dy={dy}"
        msg = f'📜 {memory}'
        return ActionResult(extracted_content=msg, long_term_memory=memory)

    except Exception as e:
        # Keyboard fallback via CDP
        try:
            if params.left:
                await key_event(cdp, 'keyDown', 'ArrowLeft', code='ArrowLeft')
                await key_event(cdp, 'keyUp', 'ArrowLeft', code='ArrowLeft')
            elif params.right:
                await key_event(cdp, 'keyDown', 'ArrowRight', code='ArrowRight')
                await key_event(cdp, 'keyUp', 'ArrowRight', code='ArrowRight')
            elif params.up:
                await key_event(cdp, 'keyDown', 'PageUp', code='PageUp')
                await key_event(cdp, 'keyUp', 'PageUp', code='PageUp')
            else:
                await key_event(cdp, 'keyDown', 'PageDown', code='PageDown')
                await key_event(cdp, 'keyUp', 'PageDown', code='PageDown')
            memory = f"Scrolled via keyboard fallback"
            msg = f'📜 {memory}'
            return ActionResult(extracted_content=msg, long_term_memory=memory)

        except Exception as kb_error:
            return ActionResult(error=f"ScrollAction completely failed: {e} / {kb_error}")


@tools.registry.action(description="Submits form by pressing Enter on element at index. Resolves element, clicks to focus, then dispatches Enter key via CDP. Use on input fields within forms.")
async def submit_action(params: MouseParams, browser_session: BrowserSession) -> ActionResult:
    cdp = await get_cdp_session(browser_session)
    node: EnhancedDOMTreeNode = await browser_session.get_element_by_index(params.index)
    if node is None:
        raise ValueError(f'Element index {params.index} not found in browser state')

    xpath: str = node.xpath
    absolute_position: DOMRect = node.absolute_position
    if absolute_position:
        x, y = await element_center_xy(absolute_position)

    await mouse_move(cdp, x, y)
    await mouse_click(cdp, x, y, button='left', click_count=1)
    await key_event(cdp, 'keyDown', 'Enter', code='Enter', key_code=13)
    await key_event(cdp, 'keyUp', 'Enter', code='Enter', key_code=13)
    memory = f"Submitted via Enter at ({x},{y}) on element {xpath}"
    msg = f'🔍 {memory}'

    return ActionResult(extracted_content=msg, long_term_memory=memory)


@tools.registry.action(
    description="Asserts text exists in page HTML. Uses CDP Runtime.evaluate to get documentElement.outerHTML and checks if text_to_assert is present. Returns success=True if found, False otherwise.",
    param_model=AssertParams,
)
async def assert_action(params: AssertParams, browser_session: BrowserSession) -> ActionResult:
    try:
        cdp = await get_cdp_session(browser_session)
        result = await cdp.cdp_client.send.Runtime.evaluate(
            params={'expression': 'document.documentElement.outerHTML', 'returnByValue': True},
            session_id=cdp.session_id,
        )
        page_content = result.get('result', {}).get('value', '')
        ok = params.text_to_assert in page_content
        memory = f"Asserted '{params.text_to_assert}' => {ok}"
        msg = f'🔍 {memory}'
        return ActionResult(
            extracted_content=msg,
            long_term_memory=memory,
            success=ok,
        )
    except Exception as e:
        return ActionResult(error=f"AssertAction failed: {e}")


@tools.registry.action(
    description="Drag-and-drop from source_index to target_index. Resolves both elements from browser_state, gets coordinates, moves to source, dispatches mousePressed, moves to target, dispatches mouseReleased via CDP.",
    param_model=DragDropParams,
)
async def drag_and_drop_action(params: DragDropParams, browser_session: BrowserSession) -> ActionResult:
    try:
        cdp = await get_cdp_session(browser_session)
        source_node: EnhancedDOMTreeNode = await browser_session.get_element_by_index(params.source_index)
        if source_node is None:
            raise ValueError(f'Element index {params.source_index} not found in browser state')
        source_absolute_position: DOMRect = source_node.absolute_position
        if source_absolute_position:
            sx, sy = await element_center_xy(source_absolute_position)

        target_node: EnhancedDOMTreeNode = await browser_session.get_element_by_index(params.target_index)
        if target_node is None:
            raise ValueError(f'Element index {params.target_index} not found in browser state')
        target_absolute_position: DOMRect = target_node.absolute_position
        if target_absolute_position:
            tx, ty = await element_center_xy(target_absolute_position)
        await mouse_move(cdp, sx, sy)
        await cdp.cdp_client.send.Input.dispatchMouseEvent(
            params={'type': 'mousePressed', 'x': sx, 'y': sy, 'button': 'left', 'clickCount': 1, 'modifiers': 0},
            session_id=cdp.session_id,
        )
        await mouse_move(cdp, tx, ty)
        await cdp.cdp_client.send.Input.dispatchMouseEvent(
            params={'type': 'mouseReleased', 'x': tx, 'y': ty, 'button': 'left', 'clickCount': 1, 'modifiers': 0},
            session_id=cdp.session_id,
        )
        memory = f"DragAndDrop from ({sx},{sy}) to ({tx},{ty})"
        msg = f'🖱️ {memory}'
        return ActionResult(extracted_content=msg, long_term_memory=memory)
    except Exception as e:
        return ActionResult(error=f"DragAndDropAction failed: {e}")


@tools.registry.action(
    description="Left-click drag from source_index to target_index with interpolated steps. Resolves elements from browser_state, dispatches mousePressed at source, moves mouse through intermediate positions (controlled by steps param), then mouseReleased at target via CDP.",
    param_model=LeftClickDragParams,
)
async def left_click_drag_action(params: LeftClickDragParams, browser_session: BrowserSession) -> ActionResult:
    try:
        cdp = await get_cdp_session(browser_session)
        source_node: EnhancedDOMTreeNode = await browser_session.get_element_by_index(params.source_index)
        if source_node is None:
            raise ValueError(f'Element index {params.source_index} not found in browser state')
        source_absolute_position: DOMRect = source_node.absolute_position
        if source_absolute_position:
            sx, sy = await element_center_xy(source_absolute_position)

        target_node: EnhancedDOMTreeNode = await browser_session.get_element_by_index(params.target_index)
        if target_node is None:
            raise ValueError(f'Element index {params.target_index} not found in browser state')
        target_absolute_position: DOMRect = target_node.absolute_position
        if target_absolute_position:
            tx, ty = await element_center_xy(target_absolute_position)

        await mouse_move(cdp, sx, sy)
        await cdp.cdp_client.send.Input.dispatchMouseEvent(
            params={'type': 'mousePressed', 'x': sx, 'y': sy, 'button': 'left', 'clickCount': 1, 'modifiers': 0},
            session_id=cdp.session_id,
        )
        steps = max(1, int(params.steps))
        for step in range(steps):
            progress = (step + 1) / steps
            ix = int(sx + (tx - sx) * progress)
            iy = int(sy + (ty - sy) * progress)
            await mouse_move(cdp, ix, iy)
            await asyncio.sleep(0.01)
        await cdp.cdp_client.send.Input.dispatchMouseEvent(
            params={'type': 'mouseReleased', 'x': tx, 'y': ty, 'button': 'left', 'clickCount': 1, 'modifiers': 0},
            session_id=cdp.session_id,
        )
        memory = f"LeftClickDrag from ({sx},{sy}) to ({tx},{ty})"
        msg = f'🖱️ {memory}'

        return ActionResult(extracted_content=msg, long_term_memory=memory)
    except Exception as e:
        return ActionResult(error=f"LeftClickDragAction failed: {e}")


@tools.registry.action(
    description="Captures screenshot using CDP Page.captureScreenshot. If full_page=True, captures entire scrollable area. If file_path provided, saves PNG to disk. Returns base64 data.",
    param_model=ScreenshotParams,
)
async def screenshot_action(params: ScreenshotParams, browser_session: BrowserSession) -> ActionResult:
    try:
        cdp = await get_cdp_session(browser_session)
        params_dict: dict = {'format': 'png'}
        if params.full_page:
            metrics = await cdp.cdp_client.send.Page.getLayoutMetrics(session_id=cdp.session_id)
            viewport_width = metrics['layoutViewport']['clientWidth']
            viewport_height = metrics['layoutViewport']['clientHeight']
            params_dict['clip'] = {
                'x': 0,
                'y': 0,
                'width': viewport_width,
                'height': viewport_height,
                'scale': 1,
            }
            result = await cdp.cdp_client.send.Page.captureScreenshot(params=params_dict, session_id=cdp.session_id)
        if params.file_path:
            import base64 as _b64
            image = _b64.b64decode(result['data'])
            with open(params.file_path, 'wb') as f:
                f.write(image)
        memory = 'Requested screenshot for next observation'
        msg = f'📸 {memory}'

        return ActionResult(extracted_content=msg, long_term_memory=memory)
    except Exception as e:
        return ActionResult(error=f"ScreenshotAction failed: {e}")


@tools.registry.action(
    description="Sends keyboard keys/shortcuts via CDP Input.dispatchKeyEvent. Supports combinations like 'Control+C', 'Alt+F4', single keys like 'Enter', 'Escape'. Parses modifiers and dispatches keyDown+keyUp.",
    param_model=KeyParams,
)
async def send_keys_iwa_action(params: KeyParams, browser_session: BrowserSession) -> ActionResult:
    try:
        cdp = await get_cdp_session(browser_session)
        parts = [p.strip() for p in params.keys.split('+')]
        mod, main = modifiers_from_combo(parts)
        await key_event(cdp, 'keyDown', main, code=main, modifiers=mod)
        await key_event(cdp, 'keyUp', main, code=main, modifiers=mod)
        return ActionResult(extracted_content=f"Pressed {params.keys}")
    except Exception as e:
        return ActionResult(error=f"SendKeysIWAAction failed: {e}")


@tools.registry.action(
    description="Holds key down via CDP, optionally for duration_ms, then releases. If release=True, only releases the key. Use for sustained key presses or manual key state control.",
    param_model=HoldKeyParams,
)
async def hold_key_action(params: HoldKeyParams, browser_session: BrowserSession) -> ActionResult:
    try:
        cdp = await get_cdp_session(browser_session)
        if params.release:
            await key_event(cdp, 'keyUp', params.key, code=params.key)
            return ActionResult(extracted_content=f"Released {params.key}")
        await key_event(cdp, 'keyDown', params.key, code=params.key)
        if params.duration_ms:
            await asyncio.sleep(params.duration_ms / 1000.0)
            await key_event(cdp, 'keyUp', params.key, code=params.key)
        return ActionResult(extracted_content=f"Held {params.key}")
    except Exception as e:
        return ActionResult(error=f"HoldKeyAction failed: {e}")


@tools.registry.action(
    description="Retrieves all options from dropdown at index. Resolves select element from browser_state (climbs to parent select if needed), extracts all option text/value/index via CDP Runtime.evaluate. Returns formatted list of options.",
    param_model=GetDropdownParams,
)
async def get_dropdown_options_action(params: GetDropdownParams, browser_session: BrowserSession) -> ActionResult:
    try:
        cdp = await browser_session.get_or_create_cdp_session()
        node: EnhancedDOMTreeNode = await browser_session.get_element_by_index(params.index)
        if node is None:
            raise ValueError(f"Element index {params.index} not found in browser state")

        xpath: str = node.xpath
        expr = (
            "(() => {\n"
            f"  let xp = {json.dumps(xpath)};\n"
            "  try { if (!(xp.startsWith('/') || xp.startsWith('//'))) xp = '/' + xp; } catch(e) {}\n"
            "  const el = document.evaluate(xp, document, null, XPathResult.FIRST_ORDERED_NODE_TYPE, null).singleNodeValue;\n"
            "  let select = el;\n"
            "  if (!select || select.tagName.toLowerCase() !== 'select') {\n"
            "    let cur = el;\n"
            "    while (cur && cur.tagName && cur.tagName.toLowerCase() !== 'select') cur = cur.parentElement;\n"
            "    if (cur && cur.tagName && cur.tagName.toLowerCase() === 'select') select = cur;\n"
            "  }\n"
            "  if (!select || select.tagName.toLowerCase() !== 'select') { return { error: 'Element not found or not a select element' }; }\n"
            "  return {\n"
            "    options: Array.from(select.options).map((opt, index) => ({ text: opt.text.trim(), value: opt.value, index })),\n"
            "    id: select.id || null,\n"
            "    name: select.name || null\n"
            "  };\n"
            "})()"
        )
        result = await cdp.cdp_client.send.Runtime.evaluate(
            params={ 'expression': expr, 'returnByValue': True },
            session_id=cdp.session_id
        )
        options_data = (result.get('result') or {}).get('value') or {}
        if 'error' in options_data:
            raise Exception(options_data['error'])

        formatted_options = [f"{opt['index']}: text=\"{opt['text']}\"" for opt in options_data.get('options', [])]
        options_text = "\n".join(formatted_options)
        return ActionResult(extracted_content=options_text, long_term_memory=options_text)
    except Exception as e:
        logger.error(f"GetDropDownOptionsAction failed: {e}")
        return ActionResult(error=f"GetDropDownOptionsAction failed: {e}", success=False)


@tools.registry.action(
    description="Selects dropdown option at index by matching text. Resolves select from browser_state (climbs to parent if needed), finds option by case-insensitive text match or value, scrolls into view, sets selectedIndex, dispatches change event via CDP.",
    param_model=SelectDropdownParams,
)
async def select_dropdown_option_action(params: SelectDropdownParams, browser_session: BrowserSession) -> ActionResult:
    cdp_session = await browser_session.get_or_create_cdp_session()

    try:
        node: EnhancedDOMTreeNode = await browser_session.get_element_by_index(params.index)
        if node is None:
            raise ValueError(f"Element index {params.index} not found in browser state")

        xpath: str = node.xpath
        result = await cdp_session.cdp_client.send.Runtime.evaluate(
            params={
                "expression": (
                    "(() => {\n"
                    f"  let xp = {json.dumps(xpath)};\n"
                    "  try { if (!(xp.startsWith('/') || xp.startsWith('//'))) xp = '/' + xp; } catch(e) {}\n"
                    "  const el = document.evaluate(xp, document, null, XPathResult.FIRST_ORDERED_NODE_TYPE, null).singleNodeValue;\n"
                    "  let select = el;\n"
                    "  if (!select || select.tagName.toLowerCase() !== 'select') {\n"
                    "    let cur = el;\n"
                    "    while (cur && cur.tagName && cur.tagName.toLowerCase() !== 'select') cur = cur.parentElement;\n"
                    "    if (cur && cur.tagName && cur.tagName.toLowerCase() === 'select') select = cur;\n"
                    "  }\n"
                    "  if (!select || select.tagName.toLowerCase() !== 'select') {\n"
                    "    return { success: false, error: 'Element not found or not a select element' };\n"
                    "  }\n"
                    "  const options = Array.from(select.options);\n"
                    f"  const targetText = {json.dumps(params.text)}.toLowerCase();\n"
                    "  const targetOption = options.find(opt =>\n"
                    "    opt.text.trim().toLowerCase().includes(targetText) || (opt.value || '').toLowerCase() === targetText\n"
                    "  );\n"
                    "  if (!targetOption) {\n"
                    "    return { success: false, error: 'Option not found' };\n"
                    "  }\n"
                    "  try { select.scrollIntoView({ block:'center', inline:'center' }); } catch(e) {}\n"
                    "  select.selectedIndex = targetOption.index;\n"
                    "  select.dispatchEvent(new Event('change', { bubbles: true }));\n"
                    "  return { success: true, selectedIndex: targetOption.index, selectedText: targetOption.text };\n"
                    "})()"
                ),
                "returnByValue": True
            },
            session_id=cdp_session.session_id
        )

        selection_result = result.get("result", {}).get("value", {})
        success = selection_result.get("success", False)
        if not success:
            raise Exception(selection_result.get("error", "Selection failed"))

        memory = f"Selected dropdown option '{params.text}' at index {params.index}"
        msg = f'🔍 {memory}'

        return ActionResult(extracted_content=msg, long_term_memory=memory)
    except Exception as e:
        logger.error(f"SelectDropDownOptionAction failed: {e}")
        return ActionResult(error=f"SelectDropDownOptionAction failed: {e}")


class BrowserUseAgent(BaseAgent):
    def __init__(self):
        self.browser_session = None
        self.agent = None

    async def init_agent(
        self,
        task: str, 
        task_id: str = None,
        initial_url: str = None,
        relevant_data: dict = None, 
        specifications: dict = None
    ) -> None:
        self.task = task
        self.initial_url = initial_url
        self.relevant_data = relevant_data or {}
        specs = specifications or {}

        self.browser_session = BrowserSession(
            browser_profile=BrowserProfile(
                disable_security=True,
                headless=True,
                chromium_sandbox=False,
                highlight_elements=False,
                viewport={
                    "width": specs.get('viewport_width', 1920), 
                    "height": specs.get('viewport_height', 1080)
                },
                user_data_dir=None,
                locale="en-US",
            ),
        )
        logger.info(f"PROMPT: {task}")
        logger.info(f"INITIAL URL: {initial_url}")

        self.agent = Agent(
            task_id=task_id,
            task=task,
            tools=tools,
            llm=ChatOpenAI(model='gpt-4o-mini'),
            calculate_cost=True,
            generate_gif=True,
            browser_session=self.browser_session,
            max_actions_per_step=1,
            initial_actions=[
                {'navigate_action': {'url': initial_url}}
            ] if initial_url else []
        )

        # Sanity log: list registered action names to ensure defaults are excluded
        try:
            action_names = sorted(self.agent.tools.registry.registry.actions.keys())
            logger.info(f"Registered actions: {action_names}")
        except Exception as e:
            logger.warning(f"Could not list registered actions: {e}")

    async def run(self, max_steps: int = 40) -> None:
        await self.agent.run(max_steps=max_steps)

    # async def take_step(self) -> Tuple[bool, bool]:
    #     if self.agent is None:
    #         await self.init_agent()

    #     return await self.agent.take_step()
    
    async def take_screenshot(self) -> str:
        screenshots = self.agent.history.screenshots()
        if len(screenshots) > 1:
            return screenshots[-1]
        else:
            return None
        
    async def close(self) -> None:
        if self.agent:
            await self.agent.close()
        if self.browser_session:
            await self.browser_session.stop()
        
    def add_new_task(self, new_task: str) -> None:
        self.task = new_task
        if self.agent is not None:
            self.agent.add_new_task(new_task)

    def get_model_thought(self) -> dict:
        model_thoughts = self.agent.history.model_thoughts()
        if not model_thoughts:
            return None

        next_goal = model_thoughts[-1].next_goal
        evaluation_previous_goal = model_thoughts[-1].evaluation_previous_goal
        previous_success = False if 'Failed' in evaluation_previous_goal else True
        return {
            'next_goal': next_goal,
            'evaluation_previous_goal': evaluation_previous_goal,
            'previous_success': previous_success
        }
    
    def get_result(self) -> dict:
        final_result = self.agent.history.final_result()
        is_successful = self.agent.history.is_successful()
        return {
            'content': final_result,
            'success': is_successful
        }
    
    def generate_gif(self, output_path: Path) -> str:
        try:
            create_history_gif(
                task=self.task,
                history=self.agent.history,
                output_path=str(output_path),
            )

            with open(output_path, 'rb') as f:
                base64_string = base64.b64encode(f.read()).decode('utf-8')
                return base64_string
        except Exception as e:
            logger.error(f'Error generating GIF: {e}')
            return ""

    def get_history(self) -> dict:
        return self.agent.history
