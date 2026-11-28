from typing import Optional
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def plot_heatmap(df:pd.DataFrame, save_path:Optional[str]=None, plot_results:bool=True):
    col_lst = df.columns.tolist()
    plt.rcParams.update({'font.size':20})
    plt.figure(figsize=(12, 8))
    sns.heatmap(data=df.pivot_table(index=col_lst[0], columns=col_lst[1], values=col_lst[2]), annot=True, cbar_kws={'label':col_lst[2]})
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(os.path.join(save_path, "heatmap.png"), dpi=300)

    plt.figure(figsize=(10, 6))
    axs1 = df.groupby(by=[col_lst[0]])[col_lst[2]].mean().plot(ylabel=f'Average {col_lst[2]}')
    if save_path is not None:
        axs1.set_title(f'Average {col_lst[2]} by {col_lst[0]}')
        plt.savefig(os.path.join(save_path, f"average_by_{col_lst[0]}.png"), dpi=300)

    plt.figure(figsize=(10, 6))
    axs2 = df.groupby(by=[col_lst[1]])[col_lst[2]].mean().plot(ylabel=f'Average {col_lst[2]}')
    if save_path is not None:
        axs2.set_title(f'Average {col_lst[2]} by {col_lst[1]}')
        plt.savefig(os.path.join(save_path, f"average_by_{col_lst[1]}.png"), dpi=300)

    if plot_results:
        plt.show()
    