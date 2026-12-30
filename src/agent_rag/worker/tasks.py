from agent_rag.worker.celery_app import celery_app


@celery_app.task(name="agent_rag.run_rag_agent")
def run_rag_agent_task(prompt: str) -> str:
    from agent_rag.qa.rag_agent import run_rag_agent

    return run_rag_agent(prompt)
