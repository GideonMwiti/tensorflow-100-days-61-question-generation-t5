import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import time
import numpy as np
import tensorflow as tf
from transformers import TFT5ForConditionalGeneration, AutoTokenizer
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches

# ------------------------------------------------------------------ #
# Constants
# ------------------------------------------------------------------ #
MODEL_NAME = "mrm8488/t5-base-finetuned-question-generation-ap"

# ------------------------------------------------------------------ #
# Benchmarking Dataset
# ------------------------------------------------------------------ #
CORPUS = [
    {
        "context": "Python is a high-level, general-purpose programming language created by Guido van Rossum in 1991.",
        "answer": "Guido van Rossum"
    },
    {
        "context": "Photosynthesis is the process used by plants to convert light energy into chemical energy.",
        "answer": "Photosynthesis"
    },
    {
        "context": "The Titanic sank in the North Atlantic Ocean in 1912 after colliding with an iceberg.",
        "answer": "1912"
    },
    {
        "context": "Einstein developed the theory of relativity, which is one of the two pillars of modern physics.",
        "answer": "theory of relativity"
    },
    {
        "context": "The Nile River is the longest river in the world, stretching over 6,650 kilometers through northeastern Africa.",
        "answer": "Nile River"
    },
    {
        "context": "DNA replication is the biological process of producing two identical replicas of DNA from one original DNA molecule.",
        "answer": "two identical replicas"
    }
]

def main():
    print("====================================================")
    print("Project 61: Question Generation from Text (T5)")
    print("====================================================")

    # 1. Load Tokenizer & Model
    print("Step 1: Loading pre-trained T5 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    print("Step 2: Loading T5-base question generator weights (TF)...")
    # Load PyTorch weights to TensorFlow on-the-fly via from_pt=True
    model = TFT5ForConditionalGeneration.from_pretrained(MODEL_NAME, from_pt=True)
    print("  Model loaded successfully.\n")

    # 2. Run Inference and Benchmark
    print("Step 3: Generating questions and measuring latency...")
    results = []
    latencies = []
    seq_lengths = []

    for idx, item in enumerate(CORPUS):
        ctx = item["context"]
        ans = item["answer"]
        
        # Format input following the fine-tuned pattern: answer: <ans> context: <ctx> </s>
        input_text = f"answer: {ans} context: {ctx} </s>"
        
        # Tokenize
        start_time = time.time()
        features = tokenizer([input_text], return_tensors='tf')
        input_len = int(features['input_ids'].shape[1])
        
        # Generate question using Beam Search (num_beams=4) for high translation quality
        outputs = model.generate(
            input_ids=features['input_ids'],
            attention_mask=features['attention_mask'],
            max_length=64,
            num_beams=4,
            early_stopping=True
        )
        
        latency = time.time() - start_time
        question = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Strip generic prefix if model prepends "question: "
        if question.lower().startswith("question:"):
            question = question[len("question:"):].strip()
            
        latencies.append(latency)
        seq_lengths.append(input_len)
        
        # Save results
        results.append({
            "context": ctx,
            "answer": ans,
            "question": question,
            "latency": latency,
            "seq_len": input_len
        })
        
        print(f"\nSample {idx+1}:")
        print(f"  Context  : {ctx}")
        print(f"  Answer   : {ans}")
        print(f"  Question : {question}")
        print(f"  Latency  : {latency:.2f}s | Input Tokens: {input_len}")

    # 3. Create Dashboard Visuals
    print("\nStep 4: Drawing results dashboard...")
    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(2, 2, hspace=0.35, wspace=0.30)

    # ── Panel 1: Highlighted Text Viewer (Sample 1) ──
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axis('off')
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.set_title("Input Text Highlighted Viewer (Sample 1)", fontsize=12, fontweight='bold', pad=15)
    
    # Draw text boxes
    ax1.add_patch(mpatches.Rectangle((0.2, 0.5), 9.6, 8.5, facecolor='#f8f9fa', edgecolor='#bdc3c7', linewidth=1.5))
    
    sample = results[0]
    ax1.text(0.5, 8.0, "CONTEXT:", fontsize=10, fontweight='bold', color='#34495e')
    # Word wrap context manually
    ctx_words = sample["context"].split()
    ctx_lines = [" ".join(ctx_words[i:i+9]) for i in range(0, len(ctx_words), 9)]
    y_coord = 7.4
    for line in ctx_lines:
        ax1.text(0.5, y_coord, line, fontsize=9.5, color='#2c3e50')
        y_coord -= 0.55
        
    y_coord -= 0.3
    ax1.text(0.5, y_coord, "TARGET ANSWER:", fontsize=10, fontweight='bold', color='#27ae60')
    y_coord -= 0.55
    ax1.text(0.5, y_coord, sample["answer"], fontsize=11, fontweight='bold', color='#2196F3',
             bbox=dict(facecolor='#e3f2fd', edgecolor='#2196F3', boxstyle='round,pad=0.2'))
             
    y_coord -= 0.8
    ax1.text(0.5, y_coord, "GENERATED QUESTION:", fontsize=10, fontweight='bold', color='#c0392b')
    y_coord -= 0.55
    # Word wrap question
    q_words = sample["question"].split()
    q_lines = [" ".join(q_words[i:i+8]) for i in range(0, len(q_words), 8)]
    for line in q_lines:
        ax1.text(0.5, y_coord, line, fontsize=11, fontweight='bold', color='#c0392b',
                 bbox=dict(facecolor='#fde8e8', edgecolor='#f8b4b4', boxstyle='round,pad=0.2'))
        y_coord -= 0.65

    # ── Panel 2: Table Summary of Generations ──
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axis('off')
    ax2.set_title("Question Generation Summary Table", fontsize=12, fontweight='bold', pad=15)
    
    table_data = []
    for r in results:
        # Truncate context for display
        short_ctx = r["context"][:35] + "..." if len(r["context"]) > 35 else r["context"]
        table_data.append([short_ctx, r["answer"], r["question"]])
        
    table = ax2.table(
        cellText=table_data,
        colLabels=["Source Context", "Target Answer", "Generated Question"],
        loc='center',
        cellLoc='left',
        colWidths=[0.38, 0.22, 0.40]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1.0, 2.0)
    # Color header row
    for col in range(3):
        table[(0, col)].set_facecolor('#34495e')
        table[(0, col)].get_text().set_color('white')
        table[(0, col)].get_text().set_weight('bold')

    # ── Panel 3: Latency vs Sequence Length ──
    ax3 = fig.add_subplot(gs[1, 0])
    sc = ax3.scatter(seq_lengths, latencies, color='#3498db', s=120, edgecolors='black', alpha=0.85, zorder=3)
    # Draw trendline
    if len(seq_lengths) > 1:
        z = np.polyfit(seq_lengths, latencies, 1)
        p = np.poly1d(z)
        ax3.plot(np.sort(seq_lengths), p(np.sort(seq_lengths)), color='#e67e22', linestyle='--', linewidth=1.5, label='Trendline')
        
    ax3.set_title("Inference Latency vs Input Tokens", fontsize=12, fontweight='bold')
    ax3.set_xlabel("Input Sequence Length (Tokens)")
    ax3.set_ylabel("Inference Latency (Seconds)")
    ax3.grid(True, linestyle='--', alpha=0.5)
    ax3.legend(fontsize=9)

    # ── Panel 4: T5 Flowchart Schematic ──
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis('off')
    ax4.set_xlim(0, 10)
    ax4.set_ylim(0, 10)
    ax4.set_title("T5 Text-to-Text Attention Pipeline", fontsize=12, fontweight='bold')

    boxes = [
        (5.0, 9.2, "Encoder Input Sequence", "Format: \"answer: [X] context: [Y] </s>\"", "#34495e"),
        (5.0, 7.2, "T5 Self-Attention Encoder", "Extracts dense bidirectional semantic contextual embeddings", "#2980b9"),
        (5.0, 5.2, "Cross-Attention Encoder-Decoder Bottleneck", "Encoder outputs feed into Decoder key/value projections", "#8e44ad"),
        (5.0, 3.2, "Autoregressive Decoder + Beam Search", "Generates question tokens word-by-word with beam search", "#27ae60"),
        (5.0, 1.2, "Target Question Output", "Decoded sequence representing generated question", "#d35400")
    ]
    for x, y_coord, title, desc, color in boxes:
        ax4.add_patch(mpatches.FancyBboxPatch(
            (x - 3.8, y_coord - 0.65), 7.6, 1.3,
            boxstyle="round,pad=0.08", facecolor=color, alpha=0.15, edgecolor=color, linewidth=2.0))
        ax4.text(x, y_coord + 0.15, title, ha='center', va='center', fontsize=9.5, color=color, fontweight='bold')
        ax4.text(x, y_coord - 0.35, desc, ha='center', va='center', fontsize=7.5, color='#444444')
        if y_coord > 2.0:
            ax4.annotate('', xy=(x, y_coord - 0.73), xytext=(x, y_coord - 1.48),
                         arrowprops=dict(arrowstyle="->", color="#95a5a6", lw=2.0))

    fig.suptitle("Project 61: Question Generation from Text (T5-base)\n"
                 "Pretrained Transformer Seq2Seq Model  |  Beam Search Decode (num_beams=4)",
                 fontsize=14, fontweight='bold', color='#2c3e50')
                 
    output_filename = "question_generation_results.png"
    plt.savefig(output_filename, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"[OK] Evaluation dashboard saved as '{output_filename}'")
    print("====================================================")

if __name__ == "__main__":
    main()
