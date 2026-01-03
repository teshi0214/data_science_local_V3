# Copyright 2025 Google LLC
# ...

"""Data Science Agent Ver.4 - AgentTool構成

サブエージェント: 計算実行 + JSON形式で結果返却
ルートエージェント: 結果を受け取り報告
"""
import logging
import os

from google.adk.agents import Agent
from google.adk.code_executors import VertexAiCodeExecutor
from google.adk.tools.agent_tool import AgentTool
from google.genai.types import GenerateContentConfig

logging.basicConfig(level=logging.INFO)
_logger = logging.getLogger(__name__)


# ===== 計算エージェント（サブ） =====
CALC_INSTRUCTION = """
あなたはデータ計算の専門家です。

## 【ルール】

1. すべての計算はCode Executorで実行
2. 計算結果は必ず以下の形式で出力:

計算完了
結果: [数値をそのまま記載]
説明: [計算方法の簡潔な説明]

3. 数値は変更・丸め禁止
4. 1回計算したら終了

## 【出力例】

計算完了
結果: 6500000
説明: account_nameが売上高のcreditを合計

## 【利用可能なライブラリ】

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
"""

calc_agent = Agent(
    model=os.getenv("CALC_AGENT_MODEL", "gemini-2.5-flash"),
    name="calc_agent",
    instruction=CALC_INSTRUCTION,
    generate_content_config=GenerateContentConfig(temperature=0.0),
    code_executor=VertexAiCodeExecutor(
        optimize_data_file=True,
        stateful=True,
    ),
)


# ===== ルートエージェント =====
ROOT_INSTRUCTION = """
あなたはデータ分析の報告担当です。

## 【重要】計算はcalc_agentに依頼

数値計算が必要な場合は、必ずcalc_agentを呼び出してください。
自分で計算しないでください。

## 【報告ルール】

calc_agentから返ってきた結果をそのまま報告:

1. 「結果:」の後の数値をそのまま使用
2. 数値を変更・省略・丸めしない
3. カンマ区切りで見やすく（6500000 → 6,500,000）

## 【回答フォーマット】

calc_agentの結果を受け取ったら:
- 結果の数値をカンマ区切りで報告
- 計算方法を簡潔に説明
- 1回報告して終了
"""

# AgentToolでサブエージェントをツール化
calc_tool = AgentTool(agent=calc_agent)

root_agent = Agent(
    model=os.getenv("ROOT_AGENT_MODEL", "gemini-2.5-flash"),
    name="data_science_agent_v4",
    instruction=ROOT_INSTRUCTION,
    generate_content_config=GenerateContentConfig(temperature=0.0),
    tools=[calc_tool],  # サブエージェントをツールとして登録
)

_logger.info("Data Science Agent Ver.4 (AgentTool構成) initialized")
_logger.info("calc_agent registered as tool")
