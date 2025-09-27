import gradio as gr
from pathlib import Path
from src.search import search_text
from src.ingest import ingest_folder
from src.config import VIDEO_DIR

def do_ingest(folder):
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    return ingest_folder(Path(folder))

def do_search(q, k):
    res = search_text(q, int(k))
    lines = []
    for _, r in res.iterrows():
        lines.append(f"{r['video_path']}  [{r['t_start']:.1f}s - {r['t_end']:.1f}s]  score={r['score']:.3f}")
    return "\n".join(lines)

with gr.Blocks() as demo:
    gr.Markdown("# Video Retrieval Demo")
    with gr.Tab("Ingest"):
        folder = gr.Textbox(label="Videos folder", value="data/videos")
        btn_i = gr.Button("Index")
        out_i = gr.Textbox(label="Status")
        btn_i.click(do_ingest, inputs=folder, outputs=out_i)

    with gr.Tab("Search"):
        q = gr.Textbox(label="Query", value="a brief explanation of Starry Night by Van Gogh")
        k = gr.Slider(1, 20, value=5, step=1, label="top-k")
        btn_s = gr.Button("Search")
        out_s = gr.Textbox(label="Results", lines=10)
        btn_s.click(do_search, inputs=[q, k], outputs=out_s)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
