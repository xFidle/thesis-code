from pydantic import BaseModel, ConfigDict


class YoutubeSearchResult(BaseModel):
    id: str
    url: str
    model_config = ConfigDict(extra="allow")
