import os
from langchain_community.tools import TavilySearchResults, WikipediaQueryRun, ArxivQueryRun
from langchain_community.utilities import WikipediaAPIWrapper, ArxivAPIWrapper

def get_tools():
    tools = []

    tavily_key = os.getenv("TAVILY_API_KEY")
    if tavily_key:
        tools.append(TavilySearchResults(max_results=3))
    
    wiki = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
    tools.append(wiki)

    arxiv = ArxivQueryRun(api_wrapper=ArxivAPIWrapper())
    tools.append(arxiv)

    return tools

def external_search(query: str):

    tools = get_tools()

    for tool in tools:
        # try:
            result = tool.run(query)
            if result and len(result) > 30:  # crude filter: skip empty/too short
                return f"External info from {tool.name}:\n{result}"
        # except Exception:
        #     continue
    
    return "Sorry, I couldn't find anything externally."
