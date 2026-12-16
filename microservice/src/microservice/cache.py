import functools
import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from enum import Enum, auto
from types import CoroutineType, TracebackType
from typing import Any, Self, override

from pydantic import BaseModel
from redis.asyncio import Redis
from redis.exceptions import RedisError

from microservice.settings import CacheScheme, CacheSettings

logger = logging.getLogger(__name__)


class CacheStatus(Enum):
    HIT = auto()
    MISS = auto()
    SUCCESS = auto()
    ERROR = auto()


@dataclass(frozen=True)
class CacheResult[T]:
    value: T | None
    status: CacheStatus


type Cacheable[**P, T] = Callable[P, CoroutineType[Any, Any, T]]


class PydanticCache(ABC):
    @abstractmethod
    async def get[T: BaseModel](self, key: str, model: type[T]) -> CacheResult[T]: ...
    @abstractmethod
    async def set(self, key: str, value: BaseModel, ttl: timedelta | None) -> CacheStatus: ...
    @abstractmethod
    async def check(self) -> bool: ...
    @abstractmethod
    async def aclose(self) -> None: ...

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        await self.aclose()

    def wrap[T: BaseModel, **P](
        self,
        func: Cacheable[P, T],
        key_fn: Callable[P, str],
        model: type[T],
        ttl: timedelta | None,
    ) -> Cacheable[P, T]:

        @functools.wraps(func)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            key = key_fn(*args, **kwargs)
            cached_result = await self.get(key, model)
            logger.info("Cache %s for %s", cached_result.status.name, key)
            if cached_result.status is CacheStatus.HIT:
                assert cached_result.value is not None
                return cached_result.value
            result = await func(*args, **kwargs)
            await self.set(key, result, ttl)
            return result

        return wrapper


class InMemoryCache(PydanticCache):
    def __init__(self) -> None:
        self.cache: dict[str, BaseModel] = {}

    @override
    async def get[T: BaseModel](self, key: str, model: type[T]) -> CacheResult[T]:
        value = self.cache.get(key)
        return (
            CacheResult(status=CacheStatus.HIT, value=value)
            if isinstance(value, model)
            else CacheResult(status=CacheStatus.MISS, value=None)
        )

    @override
    async def set(self, key: str, value: BaseModel, ttl: timedelta | None) -> CacheStatus:
        self.cache[key] = value
        return CacheStatus.SUCCESS

    @override
    async def check(self) -> bool:
        return True

    @override
    async def aclose(self) -> None:
        pass


class RedisCache(PydanticCache):
    def __init__(self, conn: Redis) -> None:
        self.conn = conn

    @override
    async def get[T: BaseModel](self, key: str, model: type[T]) -> CacheResult[T]:
        try:
            raw = await self.conn.get(key)
            if raw is None:
                return CacheResult(status=CacheStatus.MISS, value=None)
            return CacheResult(status=CacheStatus.HIT, value=model.model_validate_json(raw))
        except RedisError, OSError:
            logger.warning("Cache read failed for %s", key, exc_info=True)
            return CacheResult(status=CacheStatus.ERROR, value=None)

    @override
    async def set(self, key: str, value: BaseModel, ttl: timedelta | None) -> CacheStatus:
        try:
            raw = value.model_dump_json()
            await self.conn.set(key, raw, ex=ttl)
            return CacheStatus.SUCCESS
        except RedisError, OSError:
            logger.warning("Cache write failed for %s", key, exc_info=True)
            return CacheStatus.ERROR

    @override
    async def check(self) -> bool:
        try:
            await self.conn.ping()  # pyright: ignore[reportUnknownMemberType]
        except RedisError, OSError:
            logger.warning("Cache ping failed", exc_info=True)
            return False
        return True

    @override
    async def aclose(self) -> None:
        await self.conn.aclose()


def cache_from_settings(s: CacheSettings) -> PydanticCache:
    match s.url_scheme:
        case CacheScheme.REDIS:
            return RedisCache(Redis.from_url(s.url))  # pyright: ignore[reportUnknownMemberType]
        case CacheScheme.MEMORY:
            return InMemoryCache()


def key[**P](prefix: str) -> Callable[P, str]:
    def key(*args: P.args, **kwargs: P.kwargs) -> str:
        named = (f"{k}={v}" for k, v in sorted(kwargs.items()) if v is not None)
        return ":".join([prefix, *map(str, args), *named])

    return key
