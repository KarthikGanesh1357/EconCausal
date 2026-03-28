from fastapi import FastAPI
from agno.os import AgentOS
from team.causal_team import causal_team
import os

app_instance = AgentOS(
    teams=[causal_team],
    name="CausalEcon",
)

app = app_instance.get_app()
