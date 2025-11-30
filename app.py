import asyncio
import os
import sys
import re
import streamlit as st
from dotenv import load_dotenv

# --- FIX FOR WINDOWS & STREAMLIT ASYNC ISSUES ---
# 1. Apply nest_asyncio to allow nested event loops in Streamlit
import nest_asyncio
nest_asyncio.apply()

# 2. Force Windows to use ProactorEventLoop (Required for Playwright)
if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
# ------------------------------------------------

# Browser Use & LangChain Imports
from browser_use import Agent
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables (API keys) from .env file
load_dotenv()

async def generate_meme(query: str) -> str | None:
    # Get key from environment
    api_key = os.getenv("GOOGLE_API_KEY")
    
    if not api_key:
        st.error("❌ GOOGLE_API_KEY not found in .env file")
        return None

    # Initialize Gemini 2.0 Flash
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash", 
        api_key=api_key,
        temperature=0.0
    )

    task_description = (
        "You are a meme generator expert. You are given a query and you need to generate a meme for it.\n"
        "1. Go to https://imgflip.com/memetemplates \n"
        "2. Click on the Search bar in the middle and search for ONLY ONE MAIN ACTION VERB (like 'bully', 'laugh', 'cry') in this query: '{0}'\n"
        "3. Choose any meme template that metaphorically fits the meme topic: '{0}'\n"
        "   by clicking on the 'Add Caption' button below it\n"
        "4. Write a Top Text (setup/context) and Bottom Text (punchline/outcome) related to '{0}'.\n" 
        "5. Check the preview making sure it is funny and a meaningful meme. Adjust text directly if needed. \n"
        "6. Look at the meme and text on it, if it doesnt make sense, PLEASE retry by filling the text boxes with different text. \n"
        "7. Click on the Generate meme button to generate the meme\n"
        "8. Copy the image link and give it as the output\n"
    ).format(query)

    # Initialize Browser Agent
    agent = Agent(
        task=task_description,
        llm=llm,
        max_actions_per_step=15, # Increased slightly to give it room to work
        max_failures=5,
        use_vision=True
    )

    # Run the agent
    history = await agent.run()
    
    # Extract final result
    final_result = history.final_result()
    
    # Extract URL using Regex
    url_match = re.search(r'https://imgflip\.com/i/(\w+)', final_result)
    if url_match:
        meme_id = url_match.group(1)
        return f"https://i.imgflip.com/{meme_id}.jpg"
    
    # Fallback: check if the agent output the direct jpg link
    if "i.imgflip.com" in final_result:
        return final_result
        
    return None

def main():
    st.set_page_config(page_title="Gemini Meme Agent", page_icon="🥸")

    st.title("🥸 Gemini 2.0 Meme Generator")
    st.info("This agent uses Gemini 2.0 Flash to control a browser and create memes on ImgFlip.")
    
    # Check if key exists silently
    if not os.getenv("GOOGLE_API_KEY"):
        st.warning("⚠️ GOOGLE_API_KEY missing in .env file. App will not function.")

    # Main content area
    st.markdown('<p class="header-text">🎨 Describe Your Meme Concept</p>', unsafe_allow_html=True)
    
    query = st.text_input(
        "Meme Idea Input",
        placeholder="Example: 'Programmers seeing the 404 error code after deployment'",
        label_visibility="collapsed"
    )

    if st.button("Generate Meme 🚀"):
        if not query:
            st.warning("Please enter a meme idea")
            st.stop()

        with st.spinner("🧠 Gemini 2.5 is browsing ImgFlip to create your meme..."):
            try:
                # Run the async function
                meme_url = asyncio.run(generate_meme(query))
                
                if meme_url:
                    st.success("✅ Meme Generated Successfully!")
                    st.image(meme_url, caption="Generated Meme", use_container_width=True)
                    st.markdown(f"**Link:** [View Full Size]({meme_url})")
                else:
                    st.error("❌ Failed to generate meme. The agent couldn't find the final link.")
                    
            except Exception as e:
                st.error(f"Error: {str(e)}")

if __name__ == '__main__':
    main()