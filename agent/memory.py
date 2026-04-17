"""
agent/memory.py
===============
Thin wrapper around LangChain's ConversationBufferWindowMemory.
Stored in Streamlit session_state so it survives re-runs but
resets cleanly when the user uploads a new file.
"""
from langchain.memory import ConversationBufferWindowMemory


def get_memory(session_state, key: str = "agent_memory") -> ConversationBufferWindowMemory:
    """
    Retrieve or create conversation memory from Streamlit session_state.

    Parameters
    ----------
    session_state : st.session_state
    key           : session_state key used to store the memory object
    """
    if key not in session_state:
        session_state[key] = ConversationBufferWindowMemory(
            memory_key="chat_history",
            return_messages=True,
            k=10,           # keep last 10 exchanges — enough context, not too costly
        )
    return session_state[key]


def clear_memory(session_state, key: str = "agent_memory") -> None:
    """Wipe the conversation history (called on new file upload)."""
    if key in session_state:
        del session_state[key]
