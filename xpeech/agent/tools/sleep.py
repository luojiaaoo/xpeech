import asyncio

from pydantic import BaseModel, Field


class SleepArgs(BaseModel):
    seconds: int = Field(ge=1, le=30, description="等待时间，单位为秒，范围为 1 到 30")


async def sleep(args: SleepArgs) -> str:
    """异步等待指定秒数后返回，适合在重新查询任务状态前短暂等待。"""
    await asyncio.sleep(args.seconds)
    return f"已等待 {args.seconds} 秒。"
