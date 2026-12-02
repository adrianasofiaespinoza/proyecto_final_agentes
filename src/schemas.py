

from typing import Literal

from pydantic import BaseModel, Field


class RouteDecision(BaseModel):
    """Which path of the agent should handle the question."""

    route: Literal["data_query", "concept", "report"] = Field(
        description="data_query = a specific fact or number from the database; "
                    "concept = the meaning of a business term; "
                    "report = a broad overview of the business"
    )
    confidence: float = Field(ge=0, le=1, description="How sure you are, from 0 to 1")


class SQLQuery(BaseModel):
    """A SQL query that answers the user's question, used as the SQL tool's arguments."""

    sql: str = Field(description="One SQLite SELECT statement")
    tables: list[str] = Field(description="Names of the tables used in the query")
    explanation: str = Field(description="One short sentence explaining what the query does")
