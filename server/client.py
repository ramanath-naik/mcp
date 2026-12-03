import asyncio
from langchain_groq import ChatGroq

from mcp_use import MCPAgent, MCPClient
from dotenv import load_dotenv
import os

async def run_memory_chat():
    """Run a chat using MCPAgent's built-in conversation memory"""
    # Load environment variables
    load_dotenv()
    os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

    #config file path - change to your config file path
    config_file = "server/weather.json"

    print("Initializing chat...")

    # Create MCP client and agent with memory enabled
    client = MCPClient.from_config_file(config_file)
    llm = ChatGroq(model="openai/gpt-oss-120b")

    # Create MCP agent with memory enabled
    agent = MCPAgent(
        llm=llm,
        client=client,
        max_steps=15,
        memory_enabled=True,   # Enable built-in conversation memory
    )

    print("\n===== Interactive MCP Chat =====")
    print("Type 'exit' to end the chat")
    print("Type 'clear' to clear the conversation history")
    print("========================================\n")

    try:
        # Main chat loop
        while True:
            # Get user input
            user_input = input("\nYou: ")

            # Check for exit command
            if user_input.lower() in ['exit', 'quit']:
                print("Exiting chat...")
                break

            # Check for clear history command
            if user_input.lower() == 'clear':
                agent.clear_conversation_history()
                print("Conversation history cleared.")
                continue

            # Get response from agent
            print("\nAssistant: ", end="", flush=True)

            try:
                # Run agent and get response
                response = await agent.run(user_input)
                print(response)

            except Exception as e:
                print(f"\nError: {e}")

    finally:
        # Clean up
        if client and client.sessions:
            await client.close_all_sessions()

if __name__ == "__main__":
    asyncio.run(run_memory_chat())