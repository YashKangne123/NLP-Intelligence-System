"""Module 7: GPT-Based Autoregressive Text Generation (DistilGPT-2 + PyTorch)."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st
import torch

from utils.model_loader import load_gpt_model


class GPTTextGenerator:
    """Autoregressive causal language model generator powered by DistilGPT-2."""

    def __init__(self) -> None:
        self.tokenizer, self.model, self.device = load_gpt_model()

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 70,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.92,
    ) -> dict[str, Any]:
        """Generate continuation tokens autoregressively from the user prompt."""
        clean_prompt = prompt.strip()
        if not clean_prompt:
            raise ValueError("Prompt cannot be empty.")

        inputs = self.tokenizer(clean_prompt, return_tensors="pt", truncation=True, max_length=512)
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)
        prompt_len = input_ids.shape[1]

        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                no_repeat_ngram_size=2,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generated_only_ids = output_ids[0][prompt_len:]
        continuation = self.tokenizer.decode(generated_only_ids, skip_special_tokens=True)
        full_text = clean_prompt + continuation

        return {
            "prompt": clean_prompt,
            "continuation": continuation,
            "full_text": full_text,
            "prompt_tokens": int(prompt_len),
            "generated_tokens": int(len(generated_only_ids)),
        }


SAMPLE_PROMPTS = {
    "AI & Future": "Artificial intelligence and natural language processing will transform education because",
    "Sci-Fi Story": "When the spaceship finally landed on the glowing cyan planet, the crew discovered",
    "Tech Blog": "Building a modern machine learning pipeline with PyTorch requires careful attention to",
}


def render_text_generation_page() -> None:
    """Render Module 7 Streamlit dashboard."""
    st.header("7️⃣ Module 7: GPT-Based Text Generation (DistilGPT-2)")
    st.caption(
        "Model: `distilgpt2` (Decoder-Only Causal LM) • "
        "Generates text token-by-token using temperature and nucleus sampling."
    )

    preset = st.selectbox("Choose a Prompt Preset (or edit below):", list(SAMPLE_PROMPTS.keys()))
    prompt = st.text_area("Enter your prompt:", value=SAMPLE_PROMPTS[preset], height=110)

    c1, c2, c3 = st.columns(3)
    max_tokens = c1.slider("Max New Tokens", min_value=20, max_value=160, value=70, step=10)
    temperature = c2.slider("Temperature (Creativity)", min_value=0.2, max_value=1.5, value=0.8, step=0.1)
    top_p = c3.slider("Top-p (Nucleus Sampling)", min_value=0.5, max_value=1.0, value=0.92, step=0.02)

    if st.button("✨ Generate Continuation", type="primary"):
        if not prompt.strip():
            st.warning("Please enter a prompt first.")
            return

        try:
            with st.spinner("Generating tokens autoregressively with DistilGPT-2..."):
                generator = GPTTextGenerator()
                res = generator.generate(
                    prompt,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                )

            m1, m2, m3 = st.columns(3)
            m1.metric("Prompt Tokens", res["prompt_tokens"])
            m2.metric("Generated Tokens", res["generated_tokens"])
            m3.metric("Temperature", f"{temperature}")

            st.subheader("📝 Generated Output (Prompt vs. Continuation)")
            prompt_html = html.escape(res["prompt"])
            cont_html = html.escape(res["continuation"])
            st.markdown(
                "<div style='padding:16px; border-radius:10px; background:#061a28; "
                "border:1px solid rgba(0,245,212,0.3); line-height:1.9; font-size:15px;'>"
                f"<span style='color:#94a3b8;'>{prompt_html}</span>"
                f"<span style='color:#00f5d4; font-weight:600;'>{cont_html}</span>"
                "</div>",
                unsafe_allow_html=True,
            )

            with st.expander("📘 How Autoregressive Generation Works"):
                st.markdown(
                    """
                    1. **Causal Self-Attention:** Unlike BERT (which sees left & right context), GPT only attends to **previous tokens**.
                    2. **Next-Token Prediction:** At step $t$, DistilGPT-2 outputs logits over all 50,257 vocabulary tokens for token $t+1$.
                    3. **Temperature Scaling:** Divides logits by $T$ before softmax — low $T$ (`0.3`) makes output focused/deterministic; high $T$ (`1.2`) increases creativity/randomness.
                    4. **Feedback Loop:** The sampled token is appended to the sequence and fed back in to predict the next token, repeating until `max_new_tokens` or `<|endoftext|>`.
                    """
                )
        except Exception as exc:
            st.error(f"Text generation failed: {exc}")
