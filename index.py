
import gradio as gr
from fastapi import FastAPI

from app_groq import demo

app = gr.mount_gradio_app(
    FastAPI(),
    demo,
    path="/"
)
