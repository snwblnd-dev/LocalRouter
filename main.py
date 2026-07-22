
from gpt_cache import init_semantic_cache


from ollama_router import generate_answer

if __name__ == "__main__":


    init_semantic_cache()
    print(generate_answer(prompt="what are the most common programming languages studied by college students?"))





