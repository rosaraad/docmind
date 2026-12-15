import os
import asyncio
from google import genai
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    Faithfulness,
    ContextPrecision,
    ContextRecall
)

MODEL = "gemini-3.5-flash-lite"

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

evaluator_llm = llm_factory(
    MODEL,
    provider="google",
    client=client
)

faithfulness = Faithfulness(llm=evaluator_llm)
context_precision = ContextPrecision(llm=evaluator_llm)
context_recall = ContextRecall(llm=evaluator_llm)


async def main():
    user_input = "هری پاتر در چه سنی متوجه شد که جادوگر است؟"

    response = "هری پاتر در یازده‌سالگی متوجه شد که جادوگر است."

    retrieved_contexts = [
        "هری تا یازده‌سالگی از جادوگر بودن خود اطلاعی نداشت و در این سن نامه هاگوارتز را دریافت کرد."
    ]

    reference = "هری پاتر در یازده‌سالگی متوجه شد که جادوگر است."

    faithfulness_score = await faithfulness.ascore(
        user_input=user_input,
        response=response,
        retrieved_contexts=retrieved_contexts
    )

    precision_score = await context_precision.ascore(
        user_input=user_input,
        retrieved_contexts=retrieved_contexts,
        reference=reference
    )

    recall_score = await context_recall.ascore(
        user_input=user_input,
        retrieved_contexts=retrieved_contexts,
        reference=reference
    )

    print("Faithfulness:", faithfulness_score.value)
    print("Context Precision:", precision_score.value)
    print("Context Recall:", recall_score.value)


if __name__ == "__main__":
    asyncio.run(main())
