import time

import ollama
from gptcache.adapter.api import get, put


def generate_answer(prompt:str, model_name: str = "llama3") -> str:

    #track how long the query takes
    start_time = time.time()

    cached_response = get(prompt)

    if cached_response:
        print(f"Cache HIT in {time.time() - start_time:.3f}s")
        return cached_response

    print("Cache MISS. Generating new response...")
    response =  ollama.generate(model=model_name, prompt=prompt)
    answer = response["response"]

    put(prompt, answer)
    return answer
