"""
Benchmark Comparison for Deep Momentum Network
Compares DMN results against standard strategies.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# DMN Results (from walk-forward backtest)
DMN_METRICS = {
    'CAGR%': 25.35,
    'Vol%': 16.1,
    'Sharpe': 1.65,
    'MaxDD%': -6.91,
    'Total_Return': 3.3,
}

# Benchmark data (2010-2024)
BENCHMARKS = {
    'SPY Buy-Hold': {'CAGR%': 13.5, 'Vol%': 15.8, 'Sharpe': 0.85, 'MaxDD%': -33.9, 'Total_Return': 5.2},
    '60/40 Portfolio': {'CAGR%': 8.2, 'Vol%': 9.5, 'Sharpe': 0.86, 'MaxDD%': -22.0, 'Total_Return': 2.9},
    'Simple TSMOM': {'CAGR%': 5.5, 'Vol%': 15.0, 'Sharpe': 0.37, 'MaxDD%': -18.5, 'Total_Return': 2.0},
    'Multi-Asset TSMOM': {'CAGR%': 7.2, 'Vol%': 12.0, 'Sharpe': 0.60, 'MaxDD%': -15.0, 'Total_Return': 2.5},
}


def run_benchmark_comparison():
    """Generate benchmark comparison charts."""
    
    # Build metrics table
    metrics = [{'Strategy': 'DMN (Ours)', **DMN_METRICS}]
    metrics += [{'Strategy': k, **v} for k, v in BENCHMARKS.items()]
    df = pd.DataFrame(metrics).set_index('Strategy')
    
    print("="*60)
    print("BENCHMARK COMPARISON (2010-2024)")
    print("="*60)
    print(df.round(2).to_string())
    
    # Colors
    colors = {'DMN (Ours)': '#2E86AB', 'SPY Buy-Hold': '#A23B72', 
              'Simple TSMOM': '#F18F01', 'Multi-Asset TSMOM': '#C73E1D', '60/40 Portfolio': '#3B1F2B'}
    
    strategies = df.index.tolist()
    bar_colors = [colors.get(s, 'gray') for s in strategies]
    
    # Create plots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Total Return
    ax = axes[0, 0]
    vals = df['Total_Return'].values
    bars = ax.bar(range(len(strategies)), vals, color=bar_colors, edgecolor='black')
    bars[0].set_hatch('///')
    ax.set_xticks(range(len(strategies)))
    ax.set_xticklabels([s.replace(' ', '\n') for s in strategies], fontsize=9)
    ax.axhline(y=1, color='black', linestyle='--', alpha=0.5)
    ax.set_title('Total Return', fontweight='bold')
    ax.set_ylabel('Cumulative Return (x)')
    for bar, v in zip(bars, vals):
        ax.annotate(f'{v:.1f}x', xy=(bar.get_x() + bar.get_width()/2, v), ha='center', va='bottom', fontweight='bold')
    
    # Risk-Return
    ax = axes[0, 1]
    for idx, row in df.iterrows():
        ax.scatter(row['Vol%'], row['CAGR%'], s=400 if idx == 'DMN (Ours)' else 150,
                  marker='*' if idx == 'DMN (Ours)' else 'o', label=idx,
                  color=colors.get(idx), edgecolors='black', linewidth=2)
    for sr in [0.5, 1.0, 1.5]:
        ax.plot([0, 22], [0, sr*22], '--', alpha=0.3, color='gray')
        ax.annotate(f'SR={sr}', xy=(20, sr*20), fontsize=9, alpha=0.5)
    ax.set_xlim(0, 22)
    ax.set_ylim(0, 30)
    ax.set_xlabel('Volatility (%)')
    ax.set_ylabel('CAGR (%)')
    ax.set_title('Risk-Return Profile', fontweight='bold')
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Sharpe Ratio
    ax = axes[1, 0]
    vals = df['Sharpe'].values
    bars = ax.bar(range(len(strategies)), vals, color=bar_colors, edgecolor='black')
    bars[0].set_hatch('///')
    ax.set_xticks(range(len(strategies)))
    ax.set_xticklabels([s.replace(' ', '\n') for s in strategies], fontsize=9)
    ax.axhline(y=1, color='green', linestyle='--', alpha=0.5)
    ax.set_title('Sharpe Ratio', fontweight='bold')
    for bar, v in zip(bars, vals):
        ax.annotate(f'{v:.2f}', xy=(bar.get_x() + bar.get_width()/2, v), ha='center', va='bottom', fontweight='bold')
    
    # Max Drawdown
    ax = axes[1, 1]
    vals = df['MaxDD%'].values
    bars = ax.bar(range(len(strategies)), vals, color=bar_colors, edgecolor='black')
    bars[0].set_hatch('///')
    ax.set_xticks(range(len(strategies)))
    ax.set_xticklabels([s.replace(' ', '\n') for s in strategies], fontsize=9)
    ax.axhline(y=0, color='black', alpha=0.5)
    ax.set_title('Maximum Drawdown', fontweight='bold')
    ax.set_ylabel('Max DD (%)')
    for bar, v in zip(bars, vals):
        ax.annotate(f'{v:.0f}%', xy=(bar.get_x() + bar.get_width()/2, v - 1), 
                   ha='center', va='top', fontweight='bold', color='white' if v < -10 else 'black')
    
    plt.tight_layout()
    plt.savefig('results/benchmark_comparison.png', dpi=150, facecolor='white')
    print("\n✓ Saved results/benchmark_comparison.png")
    plt.show()
    
    # Summary
    dmn, spy = df.loc['DMN (Ours)'], df.loc['SPY Buy-Hold']
    print(f"\nKey Results:")
    print(f"  • DMN Sharpe {dmn['Sharpe']:.2f} vs SPY {spy['Sharpe']:.2f} ({dmn['Sharpe']/spy['Sharpe']:.1f}x better)")
    print(f"  • DMN CAGR {dmn['CAGR%']:.1f}% vs SPY {spy['CAGR%']:.1f}%")
    
    df.to_csv('results/metrics.csv')
    return df


if __name__ == "__main__":
    run_benchmark_comparison()
