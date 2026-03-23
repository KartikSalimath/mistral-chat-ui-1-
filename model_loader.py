from llama_cpp import Llama

MODEL_PATH = "models/mistral-7b-instruct-v0.2.Q4_K_M.gguf"

llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=512,              # reduce context for speed
    n_threads=6,
    n_gpu_layers=0,         # change to 20+ if GPU
    verbose=False
)

def generate_response(user_input):
    prompt = f"[INST] {user_input} [/INST]"

    output = llm(
        prompt,
        max_tokens=120,
        temperature=0.7,
        top_p=0.9,
        stop=["</s>"]
    )

    return output["choices"][0]["text"].strip()