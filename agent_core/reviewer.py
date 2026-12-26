"""Independent LangGraph reviewer node. Only the writer can change the draft."""

from pydantic import BaseModel, Field

from . import prompt


class Review(BaseModel):
    passed: bool
    feedback: str = Field(min_length=1, max_length=3000)


class ReviewerAgent:
    def __init__(self, ask, new_node):
        self.ask = ask
        self.new_node = new_node

    async def __call__(self, state):
        review = await self.ask(
            self.new_node("Review answer", "Reviewer", [state["draft_index"]]),
            prompt.REVIEWER,
            {"draft": state["draft"][:20000]},
            '{"passed":true,"feedback":"Demo review complete"}',
            lambda raw: Review.model_validate_json(raw, strict=True),
        )
        return {"review": review}
