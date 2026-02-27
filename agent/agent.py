import uuid
import logging
import asyncio
import base64
from pathlib import Path
from aiohttp import web
from dotenv import load_dotenv

from browser_use_agent import BrowserUseAgent

load_dotenv()

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


async def handle_solve_task(request: web.Request) -> web.Response:
    try:
        payload = await request.json()
    except Exception:
        return web.json_response({'error': 'Invalid JSON body'}, status=400)

    id = payload.get('id')
    prompt = payload.get('prompt')
    initial_url = payload.get('url')
    relevant_data = payload.get('relevant_data')
    specifications = payload.get('specifications')
    max_steps = payload.get('max_steps', 50)

    if not prompt:
        return web.json_response({'error': 'Missing task'}, status=400)

    agent = None
    try:
        # Initialize agent
        agent = BrowserUseAgent()
        await agent.init_agent(
            task_id=id,
            task=prompt, 
            initial_url=initial_url, 
            relevant_data=relevant_data,
            specifications=specifications
        )
        
        await agent.run(max_steps=max_steps)

        # for step in range(max_steps):
        #     try:
        #         done, valid = await asyncio.wait_for(
        #             agent.take_step(), 
        #             timeout=30
        #         )

        #         if done and valid:
        #             break

        #     except asyncio.TimeoutError:
        #         logger.error(f'Step {step} timed out')
        #         break

        result = agent.get_result()

        # Save all screenshots to disk
        screenshots_dir = Path('/root/sn36-web-agents/screenshots')
        screenshots_dir.mkdir(exist_ok=True)
        
        try:
            screenshots = agent.agent.history.screenshots()
            # Filter out None values
            valid_screenshots = [(idx, s) for idx, s in enumerate(screenshots) if s is not None]
            logger.info(f'Saving {len(valid_screenshots)} screenshots (out of {len(screenshots)} total) to {screenshots_dir}')
            
            for step_idx, (original_idx, screenshot_b64) in enumerate(valid_screenshots):
                screenshot_path = screenshots_dir / f'step_{step_idx:03d}.png'
                with open(screenshot_path, 'wb') as f:
                    f.write(base64.b64decode(screenshot_b64))
                logger.info(f'Saved screenshot: {screenshot_path} (original step {original_idx})')
        except Exception as e:
            logger.warning(f'Failed to save screenshots: {e}')

        # Build actions for evaluator: transform history model actions into {type: PascalCaseAction, ...params}
        def _snake_to_type(name: str) -> str:
            # Strip trailing _action if present, convert to PascalCase and append 'Action'
            base = name[:-7] if name.endswith('_action') else name
            parts = [p for p in base.split('_') if p]
            return ''.join(s.capitalize() for s in parts) + 'Action'

        transformed_actions = []
        try:
            history = agent.get_history()
            for item in history.model_actions():
                # item like {'navigate_action': {...}, 'interacted_element': ..., 'result': ...}
                action_keys = [k for k in item.keys() if k not in ('interacted_element', 'result')]
                if not action_keys:
                    continue
                action_name = action_keys[0]
                params = item.get(action_name, {})
                action_obj = {'type': _snake_to_type(action_name)}
                if isinstance(params, dict):
                    action_obj.update(params)
                transformed_actions.append(action_obj)
        except Exception as e:
            logger.error(f'Failed to transform actions: {e}')

    except Exception as e:
        logger.error(f'Agent init failed: {e}')
        return web.json_response({'error': str(e)}, status=500)
    finally:
        if agent:
            await agent.close()

    response_payload = {
        'actions': transformed_actions,
        'web_agent_id': str(uuid.uuid4()),
        'result': result,
    }
    logger.info(f'Response payload: {response_payload}')
    return web.json_response(response_payload, status=200)


def build_app() -> web.Application:
    app = web.Application()
    app.router.add_post('/solve_task', handle_solve_task)
    return app


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('-p', '--port', type=int, default=5000, help='Port to run the agent server on')
    args = parser.parse_args()

    web.run_app(build_app(), host='0.0.0.0', port=args.port)