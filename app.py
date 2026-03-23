from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from llama_cpp import Llama
import asyncio

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Load model once
llm = Llama(
    model_path="models/mistral-7b-instruct-v0.2.Q4_K_M.gguf",
    n_ctx=512,
    n_threads=8,
    verbose=False
)

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/chat")
async def chat(request: Request):
    data = await request.json()
    user_input = data["message"]

    async def generate():
        prompt = f"[INST] {user_input} [/INST]"

        for chunk in llm(
            prompt,
            max_tokens=150,
            temperature=0.7,
            stream=True
        ):
            token = chunk["choices"][0]["text"]
            yield token
            await asyncio.sleep(0)

    return StreamingResponse(generate(), media_type="text/plain")