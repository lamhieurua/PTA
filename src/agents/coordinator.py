"""
[LEGACY COMPATIBILITY SHIM]
Module điều phối chính (active) hiện nay là `src/agents/coordinator_agent.py`.
Tệp này chỉ re-export `PTACoordinatorAgent` để giữ tương thích ngược cho các import cũ.
"""

from src.agents.coordinator_agent import PTACoordinatorAgent

__all__ = ['PTACoordinatorAgent']
