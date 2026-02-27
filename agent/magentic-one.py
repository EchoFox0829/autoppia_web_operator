import asyncio
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_agentchat.teams import MagenticOneGroupChat
from autogen_agentchat.ui import Console
from autogen_ext.agents.web_surfer import MultimodalWebSurfer


async def main() -> None:
    model_client = OpenAIChatCompletionClient(model="gpt-4o-mini", api_key="")

    surfer = MultimodalWebSurfer(
        "test_agent",
        model_client=model_client,
        use_ocr=True,
    )
    team = MagenticOneGroupChat([surfer], model_client=model_client)
    await Console(team.run_stream(task="please gimme sequenced action list that need to do the following instruction 'Find the subnet 36 page, go to the detail page, and tell me the key alpha stats. https://www.bittensor.ai'"))
    await model_client.close()


asyncio.run(main())
