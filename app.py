from __future__ import annotations

from pathlib import Path

import gradio as gr

from config import ProjectConfig
from inference import run_inference


def run_demo(scenario: str, seed: int, max_steps: int) -> tuple[str, str]:
    try:
        result = run_inference(scenario=scenario, seed=int(seed), max_steps=int(max_steps))
    except Exception as exc:
        error_output = "[START] demo_error=true\n[END] status=failed"
        return error_output, f"Demo failed: {exc}"

    summary = result["summary"]
    summary_text = (
        f"Scenario: {summary['scenario']}\n"
        f"Seed: {summary['seed']}\n"
        f"Steps Executed: {summary['steps_executed']}\n"
        f"Total Reward: {summary['total_reward']}\n"
        f"End Reason: {summary['end_reason']}\n"
        f"Final Budget: {summary['final_budget']}\n"
        f"Overflow: {summary['overflow']}\n"
        f"Runtime Model: {summary['runtime_model']}\n"
        f"API Base URL: {summary['api_base_url']}\n"
        f"HF Token Configured: {summary['hf_token_configured']}"
    )
    return result["formatted_output"], summary_text


def create_demo() -> gr.Blocks:
    config = ProjectConfig()
    model_path = Path(config.training.model_path)
    model_status = (
        f"Checkpoint detected: `{model_path}`"
        if model_path.exists()
        else f"Checkpoint missing: `{model_path}`. Run `python train.py` before deploying."
    )

    with gr.Blocks(title="Smart Manhole DQN Demo") as demo:
        gr.Markdown(
            """
            # Smart Manhole Choke Early Alert System
            Run a trained DQN agent against the simulated multi-manhole drainage environment.
            The text output follows the required `[START]`, `[STEP]`, `[END]` format for assessment validation.
            """
        )
        gr.Markdown(model_status)

        with gr.Row():
            scenario = gr.Dropdown(
                choices=["auto", "normal", "risky", "heavy_rain"],
                value="auto",
                label="Scenario",
            )
            seed = gr.Number(value=42, precision=0, label="Seed")
            max_steps = gr.Slider(
                minimum=1,
                maximum=config.environment.max_steps,
                value=12,
                step=1,
                label="Max Inference Steps",
            )

        run_button = gr.Button("Run Inference")
        formatted_output = gr.Textbox(label="Tagged Inference Output", lines=16)
        summary_output = gr.Textbox(label="Summary", lines=10)

        run_button.click(
            fn=run_demo,
            inputs=[scenario, seed, max_steps],
            outputs=[formatted_output, summary_output],
        )

    return demo


demo = create_demo()


if __name__ == "__main__":
    demo.launch()
