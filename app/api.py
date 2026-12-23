"""Run with: uvicorn app.api:app --reload   (docs at http://localhost:8000/docs)"""
from functools import lru_cache

from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

from app.agent import Result, SupportAgent

app = FastAPI(title="Support Ticket Agent")


class Ticket(BaseModel):
    text: str = Field(min_length=3, max_length=4000)
    # Demo only: in production this comes from the login session, not the request body.
    customer_email: str = ""


@lru_cache
def get_agent() -> SupportAgent:
    return SupportAgent()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/tickets")
def handle_ticket(ticket: Ticket, agent: SupportAgent = Depends(get_agent)) -> Result:
    return agent.handle(ticket.text, ticket.customer_email)
