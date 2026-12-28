from langchain_core.prompts import ChatPromptTemplate
from citations import get_citations
from langchain_community.llms.ollama import Ollama
PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""

def res_gen(result_dict):
    result=result_dict["result"]
    processed_query=result_dict["processed_query"]
    context_text = "\n\n---\n\n".join([doc.page_content for doc in result])

    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=processed_query)

    
    sources=get_citations(results=result)

    model=Ollama(model="qwen2.5:0.5b")
    response_text=model.invoke(prompt)
    formatted_response=f"Response:{response_text}\n{sources}"
    
    print(formatted_response)
    return response_text,sources