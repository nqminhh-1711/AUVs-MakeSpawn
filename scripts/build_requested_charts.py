"""The five requested experiment charts; raw runs remain untouched."""

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "code"))
import csv
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "result"
RAD = ROOT/'radius_comparison_42_43_44'
GA = ROOT/'mm_ga_tournament_42_43_44'
DEST = ROOT/'charts'
SEEDS = [42, 43, 44]
MODELS = ['ga', 'mm_ga', 'ndqn', 'qrdqn']
NAMES = dict(ga='GA', mm_ga='MM-GA', ndqn='GA-NDQN', qrdqn='GA-QRDQN')
COLORS = dict(ga='#9B59B6', mm_ga='#2878B5', ndqn='#E08027', qrdqn='#239467')


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def finish(fig, filename, title, note, models=None):
    fig.suptitle(title, fontsize=18, fontweight='bold', y=.98)
    if models:
        handles = [plt.Line2D([0], [0], color=COLORS[m], linewidth=4, label=NAMES[m]) for m in models]
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5,.91), ncol=len(models), frameon=False, fontsize=12)
    fig.text(.5,.025,note,ha='center',va='bottom',fontsize=11,linespacing=1.5)
    fig.subplots_adjust(left=.07,right=.98,top=.78,bottom=.23,wspace=.25)
    fig.savefig(DEST/filename,dpi=180)
    plt.close(fig)


def main():
    DEST.mkdir(exist_ok=True)
    paired = read_csv(RAD/'paired_results.csv')
    ga_results = read_csv(GA/'results.csv')
    ga_history = read_csv(GA/'convergence.csv')
    values, history = {}, {}
    for seed in SEEDS:
        for model in MODELS:
            if model in ['ga', 'mm_ga']:
                row = next(r for r in ga_results if int(r['seed'])==seed and r['model']==model)
                values[seed,model,'normal'] = float(row['makespan_s'])
                h = [r for r in ga_history if int(r['seed'])==seed and r['model']==model]
            else:
                row = next(r for r in paired if int(r['seed'])==seed and r['model']==model)
                values[seed,model,'normal'] = float(row['no_radius_s'])
                h = json.loads((RAD/f'seed_{seed}'/model/'convergence.json').read_text())
            history[seed,model,'normal'] = [(float(r['elapsed_seconds']),float(r.get('best_makespan_s',r['makespan_s']))) for r in h]
            if model!='ga':
                row = next(r for r in paired if int(r['seed'])==seed and r['model']==model)
                values[seed,model,'radi'] = float(row['radius_100m_s'])
                h = json.loads((RAD/f'seed_{seed}'/model/'convergence.json').read_text())
                history[seed,model,'radi'] = [(float(r['elapsed_seconds']),float(r.get('best_makespan_s',r['makespan_s']))) for r in h]
    # One panel per method. Seeds are paired within each panel.
    fig, axes = plt.subplots(1,3,figsize=(16,6))
    for ax, model in zip(axes,MODELS[1:]):
        x = np.arange(3)
        for offset,kind,color,label in [(-.19,'normal','#8A9299','Không xét bán kính'),(.19,'radi','#2878B5','Có bán kính R = 100 m')]:
            y = [values[s,model,kind] for s in SEEDS]
            rects = ax.bar(x+offset,y,.36,color=color,label=label)
            ax.bar_label(rects,labels=[f'{v:.1f}' for v in y],padding=5,fontsize=10,rotation=0)
        ax.set(title=NAMES[model],xticks=x,xticklabels=[f'Seed {s}' for s in SEEDS],ylabel='Makespan (giây)')
        ax.set_ylim(0,3500)
        ax.grid(axis='y',alpha=.18)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.91),ncol=2,frameon=False,fontsize=12)
    finish(fig,'01_radius_effect.png','Có và không xét bán kính truyền thông — từng thuật toán',
           'Nhãn trên cột: makespan tính bằng giây, càng thấp càng tốt. Mỗi cặp cột dùng cùng seed và nghiệm gốc.\nCùng dữ liệu: 20 cảm biến, 4 AUV; bán kính chỉ thay đổi cách thực thi tuyến.')
    for kind,models,prefix,label in [('radi',MODELS[1:],'02','3 thuật toán radi (R = 100 m)'),('normal',MODELS,'03','4 thuật toán thường (không xét bán kính)')]:
        fig,axes=plt.subplots(1,3,figsize=(16,6))
        for ax,seed in zip(axes,SEEDS):
            for m in models:
                points = history[seed,m,kind]
                ax.step([p[0] for p in points],[p[1] for p in points],where='post',color=COLORS[m],linewidth=2,label=NAMES[m])
            ax.set(title=f'Seed {seed}',xlabel='Thời gian tối ưu đã ghi nhận (giây)',ylabel='Makespan tốt nhất tại tâm (giây)')
            ax.grid(alpha=.2)
        note = 'Đường thấp hơn: nghiệm tốt hơn; đạt mức ổn định sớm hơn: hội tụ nhanh hơn. Mỗi ô là một seed.\n'
        note += ('Radi là xử lý sau tối ưu: đường thể hiện mục tiêu tại tâm trước xử lý R, không phải makespan radi.' if kind=='radi' else 'GA và MM-GA: 150 thế hệ; GA-NDQN và GA-QRDQN: 10.000 bước. Ngân sách tìm kiếm khác nhau.')
        note += '\nThời gian lấy từ từng lượt chạy đã lưu; lượt GA/MM-GA và DQN thường không được chạy đồng thời.'
        finish(fig,f'{prefix}_convergence_{kind}.png',f'Tốc độ hội tụ — {label}',note,models)
        fig,axes=plt.subplots(1,3,figsize=(16,6))
        for ax,seed in zip(axes,SEEDS):
            y=[values[seed,m,kind] for m in models]
            rects=ax.bar([NAMES[m] for m in models],y,color=[COLORS[m] for m in models],width=.6)
            ax.bar_label(rects,labels=[f'{v:.2f}' for v in y],padding=6,fontsize=11)
            ax.set(title=f'Seed {seed}',ylabel='Makespan (giây)',ylim=(0,3500))
            ax.tick_params(axis='x',labelsize=11)
            ax.grid(axis='y',alpha=.18)
            ax.set_axisbelow(True)
        finish(fig,f'{prefix}_makespan_{kind}.png',f'So sánh makespan — {label}',
               'Nhãn trên cột: makespan chính xác đến 0,01 giây. Càng thấp càng tốt; trục cột bắt đầu từ 0.\nMỗi ô so sánh các thuật toán trên cùng seed và cùng dữ liệu 20 cảm biến, 4 AUV.',models)
    # Archive older rendered charts; preserve all experiment data and logs.
    archive=ROOT/'charts_archive'
    for path in list(ROOT.rglob('*.png'))+list(ROOT.rglob('*.svg'))+list(ROOT.rglob('*.pdf')):
        relative=path.relative_to(ROOT)
        if relative.parts[0] in ['charts','charts_archive','nhan_xet','reports','mmga_ablation']:
            continue
        target=archive/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            continue
        shutil.move(str(path),str(target))
    (DEST/'chart_sources.json').write_text(json.dumps(dict(seeds=SEEDS,
        conventional_ga=str(GA),radi_and_dqn=str(RAD),
        radius_convergence='Center optimizer history only; radius postprocessing has no separate training history',
        time_caveat='Recorded CPU wall times from separate executions; unequal algorithm search budgets'),indent=2))
    print('Created five charts in '+str(DEST),flush=True)


if __name__=='__main__':
    main()
