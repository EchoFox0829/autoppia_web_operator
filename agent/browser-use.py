from browser_use import Agent, ChatOpenAI
from dotenv import load_dotenv
import asyncio

load_dotenv()

async def main():
    llm = ChatOpenAI(model="gpt-4o-mini", api_key="")
    task = "please gimme sequenced action list that need to do the following instruction 'Find the subnet 36 page, go to the detail page, and tell me the key alpha stats. https://www.bittensor.ai'"
    agent = Agent(task=task, llm=llm)
    await agent.run()

if __name__ == "__main__":
    asyncio.run(main())