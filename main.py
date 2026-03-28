from agno.os import AgentOS
from agno.os.interfaces.agui import AGUI
from team.causal_team import (
    causal_team,
    study_designer,
    analyzer,
    interpreter,
    data_fetcher,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI
import uvicorn

agentos = AgentOS(
    teams=[causal_team],
    agents=[study_designer, analyzer, interpreter, data_fetcher],
    name="CausalEcon",
    interfaces=[AGUI(team=causal_team)],
)

app = agentos.get_app()

agui_router = AGUI(team=causal_team).get_router()
app.include_router(agui_router, prefix="/agentic_chat", tags=["AG-UI"])

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "causal-econ-backend"}


if __name__ == "__main__":
    print("Starting CausalEcon AgentOS with AG-UI...")
    print("AG-UI Chat Interface: http://localhost:8000/agentic_chat/agui")
    print("API Docs: http://localhost:8000/docs")
    uvicorn.run(app, host="localhost", port=8000)
