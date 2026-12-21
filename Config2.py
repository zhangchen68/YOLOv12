import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Use default matplotlib fonts (no Chinese needed)
plt.rcParams['font.family'] = 'DejaVu Sans'

def draw_area_attention_english(save_path="area_attention_structure_en.png"):
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Color definitions
    color_input  = "#D9EAD3"
    color_split  = "#CFE2F3"
    color_attn   = "#FCE5CD"
    color_concat = "#D5A6BD"
    color_out    = "#D9EAD3"

    # ========== 1. Input Feature Map ==========
    inp = patches.FancyBboxPatch((4, 8.2), 2, 0.8, boxstyle="round,pad=0.1",
                                 facecolor=color_input, edgecolor='black', linewidth=1.2)
    ax.add_patch(inp)
    ax.text(5, 8.6, "Input Feature Map", ha='center', va='center', fontweight='bold', fontsize=11)
    ax.text(5, 8.32, "(C, H, W)", ha='center', va='center', fontsize=9, style='italic')
    ax.annotate('', xy=(5, 7.7), xytext=(5, 8.2), arrowprops=dict(arrowstyle='->', lw=1.2))

    # ========== 2. Area Partition ==========
    split = patches.FancyBboxPatch((3.5, 6.9), 3, 0.8, boxstyle="round,pad=0.1",
                                   facecolor=color_split, edgecolor='black', linewidth=1.2)
    ax.add_patch(split)
    ax.text(5, 7.25, "Area Partition", ha='center', va='center', fontsize=10, fontweight='bold')
    ax.text(5, 7.0, "Split into L non-overlap areas (L=4)", ha='center', va='center', fontsize=8)
    ax.annotate('', xy=(5, 6.4), xytext=(5, 6.9), arrowprops=dict(arrowstyle='->', lw=1.2))

    # Branch arrows to each area
    split_y = 6.4
    area_centers = [2.2, 3.9, 5.5, 7.8]
    for xc in area_centers:
        ax.annotate('', xy=(xc, split_y-0.4), xytext=(xc, split_y),
                    arrowprops=dict(arrowstyle='->', lw=1.0, color='gray'))
    ax.plot([2.2, 7.8], [split_y, split_y], color='gray', lw=1.0)

    # ========== 3. Four Parallel Area Self-Attention ==========
    for i, xc in enumerate(area_centers):
        attn_box = patches.FancyBboxPatch((xc-0.9, 4.2), 1.8, 1.2, boxstyle="round,pad=0.05",
                                          facecolor=color_attn, edgecolor='black', linewidth=1.0)
        ax.add_patch(attn_box)
        ax.text(xc, 5.0, f"Area {i+1}", ha='center', va='center', fontweight='bold', fontsize=9)
        ax.text(xc, 4.7, "Self-Attention", ha='center', va='center', fontsize=8)
        ax.text(xc, 4.5, "(Q, K, V)", ha='center', va='center', fontsize=7, style='italic')
        ax.annotate('', xy=(xc, 4.15), xytext=(xc, 4.5), arrowprops=dict(arrowstyle='->', lw=1.0))

    # Converging arrows to concatenation
    concat_y = 3.2
    for xc in area_centers:
        ax.annotate('', xy=(xc, concat_y+0.2), xytext=(xc, 4.2),
                    arrowprops=dict(arrowstyle='->', lw=1.0, color='gray'))
    ax.plot([2.2, 7.8], [concat_y, concat_y], color='gray', lw=1.0)

    # ========== 4. Concatenation + Output Projection ==========
    concat = patches.FancyBboxPatch((3, 2.0), 4, 1.0, boxstyle="round,pad=0.1",
                                    facecolor=color_concat, edgecolor='black', linewidth=1.2)
    ax.add_patch(concat)
    ax.text(5, 2.6, "Concatenate", ha='center', va='center', fontsize=10, fontweight='bold')
    ax.text(5, 2.3, "Output Projection (Linear)", ha='center', va='center', fontsize=9)
    ax.annotate('', xy=(5, 1.5), xytext=(5, 2.0), arrowprops=dict(arrowstyle='->', lw=1.2))

    # ========== 5. Output Feature Map ==========
    out = patches.FancyBboxPatch((4, 0.7), 2, 0.8, boxstyle="round,pad=0.1",
                                 facecolor=color_out, edgecolor='black', linewidth=1.2)
    ax.add_patch(out)
    ax.text(5, 1.1, "Output Feature Map", ha='center', va='center', fontweight='bold', fontsize=11)
    ax.text(5, 0.85, "(C, H, W)", ha='center', va='center', fontsize=9, style='italic')

    # ========== Side annotations for optimizations ==========
    # FlashAttention
    flash = patches.FancyBboxPatch((8.2, 4.8), 1.6, 0.8, boxstyle="round,pad=0.1",
                                   facecolor='#FFF2CC', edgecolor='gray', linewidth=1.0, linestyle='--')
    ax.add_patch(flash)
    ax.text(9.0, 5.2, "FlashAttention", ha='center', va='center', fontsize=8)
    ax.text(9.0, 4.95, "Memory Optim.", ha='center', va='center', fontsize=7)
    ax.annotate('', xy=(7.8, 5.0), xytext=(8.2, 5.0),
                arrowprops=dict(arrowstyle='->', lw=0.8, linestyle='dotted', color='gray'))

    # 7x7 Depthwise Conv as Position Perceiver
    pos = patches.FancyBboxPatch((8.2, 3.2), 1.6, 0.8, boxstyle="round,pad=0.1",
                                 facecolor='#FFF2CC', edgecolor='gray', linewidth=1.0, linestyle='--')
    ax.add_patch(pos)
    ax.text(9.0, 3.6, "7x7 Depthwise Conv", ha='center', va='center', fontsize=8)
    ax.text(9.0, 3.35, "Position Perceiver", ha='center', va='center', fontsize=7)
    ax.annotate('', xy=(7.8, 3.6), xytext=(8.2, 3.6),
                arrowprops=dict(arrowstyle='->', lw=0.8, linestyle='dotted', color='gray'))

    # Title
    ax.text(5, 9.2, "Area Attention (A²) Module Structure", ha='center', va='center',
            fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"✅ Structure diagram saved to: {save_path}")

if __name__ == "__main__":
    draw_area_attention_english()