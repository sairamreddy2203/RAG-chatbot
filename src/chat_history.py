"""Chat history management for conversation memory."""

from typing import List, Dict, Optional
from dataclasses import dataclass, field
from datetime import datetime

import config


@dataclass
class Message:
    """Represents a single chat message."""
    role: str  # "user" or "assistant"
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    sources: List[Dict] = field(default_factory=list)


class ChatHistory:
    """Manages conversation history with sliding window."""

    def __init__(self, max_turns: int = config.MAX_CHAT_HISTORY):
        self.max_turns = max_turns
        self.messages: List[Message] = []

    def add_user_message(self, content: str):
        """Add a user message to history."""
        self.messages.append(Message(role="user", content=content))
        self._trim_history()

    def add_assistant_message(self, content: str, sources: Optional[List[Dict]] = None):
        """Add an assistant message to history."""
        self.messages.append(Message(
            role="assistant",
            content=content,
            sources=sources or []
        ))
        self._trim_history()

    def _trim_history(self):
        """Keep only the last max_turns * 2 messages (user + assistant pairs)."""
        max_messages = self.max_turns * 2
        if len(self.messages) > max_messages:
            self.messages = self.messages[-max_messages:]

    def get_history_for_prompt(self) -> str:
        """Format history for inclusion in LLM prompt."""
        if not self.messages:
            return "No previous conversation."

        formatted = []
        for msg in self.messages:
            role = "User" if msg.role == "user" else "Assistant"
            formatted.append(f"{role}: {msg.content}")

        return "\n".join(formatted)

    def get_messages_for_display(self) -> List[Dict]:
        """Get messages formatted for Streamlit display."""
        return [
            {
                "role": msg.role,
                "content": msg.content,
                "sources": msg.sources,
                "timestamp": msg.timestamp.isoformat()
            }
            for msg in self.messages
        ]

    def get_last_n_turns(self, n: int) -> List[Message]:
        """Get the last n conversation turns."""
        return self.messages[-(n * 2):]

    def clear(self):
        """Clear all chat history."""
        self.messages = []

    def __len__(self) -> int:
        return len(self.messages)
