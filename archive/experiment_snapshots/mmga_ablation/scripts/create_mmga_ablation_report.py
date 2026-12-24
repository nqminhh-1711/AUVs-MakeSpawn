"""Create auditable charts, statistics and Vietnamese PDF from completed runs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
import argparse
import csv
import itertools
import json
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from mmga_ablation import VARIANTS
from project_paths import RESULT_DIR

CONFIG_LABEL = {'20n_4a': '20 sensors / 4 AUVs', '40n_5a': '40 sensors / 5 AUVs'}
COLORS = dict(zip(VARIANTS, ['#102a43','#d1495b','#e69f00','#0072b2','#009e73','#a663cc','#7c6f64','#cc79a7']))
STYLES = ['-', '--', '-.', ':', '--', '-.', ':', '--']
plt.rcParams.update({'font.family':'DejaVu Sans', 'pdf.fonttype':42, 'font.size':10,
                     'axes.spines.top':False, 'axes.spines.right':False, 'axes.grid':True,
                     'grid.alpha':.18, 'figure.facecolor':'white', 'savefig.facecolor':'white'})


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def cluster_ci(values, seed=20261224):
    """Inputs already average optimizer seeds within each frozen instance."""
    values=np.asarray(values,float)
    rng=np.random.default_rng(seed)
    boot=values[rng.integers(0,len(values),size=(20000,len(values)))].mean(axis=1)
    return [float(x) for x in np.quantile(boot,[.025,.975])]


def page_text(pdf, title, subtitle, sections):
    fig=plt.figure(figsize=(8.27,11.69))
    fig.text(.085,.945,title,fontsize=20,weight='bold',color='#102a43',va='top')
    fig.text(.085,.905,subtitle,fontsize=10,color='#526777',va='top')
    y=.865
    for heading,body in sections:
        fig.text(.085,y,heading,fontsize=12,weight='bold',color='#0072b2',va='top')
        y-=.029
        lines=[]
        for paragraph in body.split('\n'):
            lines.extend(textwrap.wrap(paragraph,width=91) or [''])
        fig.text(.085,y,'\n'.join(lines),fontsize=10.1,linespacing=1.52,va='top',color='#243b53')
        y-=len(lines)*.0185+.025
    if y<.045:
        raise RuntimeError(f'Text overflow on {title}: {y}')
    fig.text(.085,.035,'mmGA | Component ablation | Frozen datasets | 24-12-2026',fontsize=8,color='#627d98')
    pdf.savefig(fig); plt.close(fig)


def figure_page(pdf,fig,title,caption):
    fig.suptitle(title,fontsize=17,weight='bold',color='#102a43',y=.975)
    fig.text(.065,.035,'\n'.join(textwrap.wrap(caption, width=133)),fontsize=9,color='#334e68',va='bottom')
    fig.subplots_adjust(top=.87,bottom=.19,wspace=.26,hspace=.4)
    pdf.savefig(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=RESULT_DIR/'mmga_ablation')
    args=parser.parse_args(); root=args.input
    manifest=json.loads((root/'run_config.json').read_text(encoding='utf-8'))
    configs=manifest['configs']; scenarios=manifest['scenarios']; seeds=manifest['seeds']
    variants=list(VARIANTS); blocks=[(c,s,seed) for c in configs for s in scenarios for seed in seeds]
    runs={}
    for c,s,seed in blocks:
        for v in variants:
            path=root/'runs'/c/f'scenario_{s:04d}'/f'seed_{seed}'/v/'solution.json'
            if not path.exists(): raise RuntimeError(f'Missing result: {path}')
            payload=json.loads(path.read_text(encoding='utf-8'))
            assert payload['run_hash']==manifest['run_hash']
            runs[c,s,seed,v]=payload
        paired=[runs[c,s,seed,v]['row'] for v in variants]
        for field in ['initial_population_sha256','matrix_sha256','initial_makespan_s']:
            assert len({p[field] for p in paired})==1
    # Structural audits are checked against recorded calls, not inferred from labels.
    for key,p in runs.items():
        c,s,seed,v=key
        calls=p['operator_calls']
        if v in ('no_vnd','no_crossover_no_vnd'): assert calls['vnd']==0
        if v in ('no_crossover','no_crossover_no_vnd'): assert calls['crossover']==0
        if v=='no_mutation': assert calls['mutation']==0
        if v=='no_restart': assert p['row']['restarts']==0
        assert all(p['history'][i]['makespan_s'] <= p['history'][i-1]['makespan_s']+1e-8
                   for i in range(1,len(p['history'])))
    summaries=[]; paired=[]; convergence=[]
    for c,s,seed in blocks:
        reference=runs[c,s,seed,'full']['row']['makespan_s']
        for v in variants:
            r=runs[c,s,seed,v]['row']
            paired.append(dict(config=c,scenario_id=s,seed=seed,variant=v,
                               degradation_pct=100*(r['makespan_s']/reference-1),
                               makespan_s=r['makespan_s'],full_makespan_s=reference))
            for h in runs[c,s,seed,v]['history']:
                convergence.append(dict(config=c,scenario_id=s,seed=seed,variant=v,**h))
    for scope in [*configs,'pooled']:
        cs=configs if scope=='pooled' else [scope]
        for v in variants:
            selected=[r for r in paired if r['config'] in cs and r['variant']==v]
            # Both sizes share physical environment seeds and nested sensor sets.
            # Resample scenario IDs jointly across sizes, never count them as independent.
            clustered=[np.mean([r['degradation_pct'] for r in selected if r['scenario_id']==s])
                       for s in scenarios]
            ci=cluster_ci(clustered)
            rows=[runs[c,s,seed,v]['row'] for c in cs for s in scenarios for seed in seeds]
            summaries.append(dict(scope=scope,variant=v,label=VARIANTS[v],
                                  n_instances=len(clustered),n_runs=len(rows),
                                  mean_makespan_s=float(np.mean([r['makespan_s'] for r in rows])),
                                  mean_degradation_pct=float(np.mean(clustered)),
                                  ci_low_pct=ci[0],ci_high_pct=ci[1],
                                  mean_improvement_pct=float(np.mean([r['improvement_pct'] for r in rows])),
                                  mean_runtime_s=float(np.mean([r['runtime_s'] for r in rows])),
                                  mean_native_calls=float(np.mean([r['native_calls'] for r in rows])),
                                  worse_runs=sum(r['degradation_pct']>1e-8 for r in selected),
                                  tied_runs=sum(abs(r['degradation_pct'])<=1e-8 for r in selected),
                                  better_runs=sum(r['degradation_pct'] < -1e-8 for r in selected)))
    write_csv(root/'paired_effects.csv',paired)
    write_csv(root/'summary.csv',summaries)
    write_csv(root/'convergence.csv',convergence)
    plots=root/'plots'; plots.mkdir(exist_ok=True)
    pooled={r['variant']:r for r in summaries if r['scope']=='pooled'}
    singles=[v for v in variants if v not in ('full','no_crossover_no_vnd')]
    ranking=sorted(singles,key=lambda v:pooled[v]['mean_degradation_pct'],reverse=True)
    lead=ranking[0]
    figures=[]
    # Scenario is the statistical unit. Seed replicates are first averaged within it.
    x=np.arange(manifest['iterations']+1)
    fig,axes=plt.subplots(2,2,figsize=(11.69,8.27))
    for col,c in enumerate(configs):
        for v,style in zip(variants,STYLES):
            relative=[]; absolute=[]
            for s in scenarios:
                rr=[]; aa=[]
                for seed in seeds:
                    p=runs[c,s,seed,v]; yy=np.array([h['makespan_s'] for h in p['history']])
                    rr.append(100*(1-yy/p['row']['initial_makespan_s'])); aa.append(yy)
                relative.append(np.mean(rr,axis=0)); absolute.append(np.mean(aa,axis=0))
            for ax,data in [(axes[0,col],relative),(axes[1,col],absolute)]:
                data=np.array(data); mean=data.mean(axis=0)
                ax.plot(x,mean,label=VARIANTS[v],color=COLORS[v],ls=style,lw=2 if v=='full' else 1.3)
            if v=='full':
                data=np.asarray(relative)
                axes[0,col].fill_between(x,data.mean(0)-data.std(0,ddof=1),data.mean(0)+data.std(0,ddof=1),color=COLORS[v],alpha=.12)
        axes[0,col].set_title(CONFIG_LABEL[c])
        axes[0,col].set_ylabel('Improvement over initial best (%)')
        axes[1,col].set_ylabel('Best makespan (s; lower is better)')
        axes[1,col].set_xlabel('Parent-pair iteration')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.94),ncol=4,fontsize=8)
    figures.append((fig,'01_convergence_iterations', 'Hội tụ theo vòng lặp',
                    'Mỗi đường là trung bình sau khi gộp 3 seed trong từng môi trường, rồi lấy trung bình 5 môi trường. Dải mờ của Full mmGA là ±1 độ lệch chuẩn giữa môi trường, không phải khoảng tin cậy. Các bản có cùng khởi tạo; số con và chi phí mỗi vòng có thể khác.'))
    fig,axes=plt.subplots(1,2,figsize=(11.69,8.27))
    for ax,c in zip(axes,configs):
        for v,style in zip(variants,STYLES):
            values=[np.mean([runs[c,s,seed,v]['row']['makespan_s'] for seed in seeds]) for s in scenarios]
            ax.plot(np.array(scenarios)+1,values,marker='o',label=VARIANTS[v],color=COLORS[v],ls=style,lw=1.6)
        ax.set_title(CONFIG_LABEL[c]); ax.set_xlabel('Frozen scenario (1-based)'); ax.set_ylabel('Final makespan (s)')
        ax.set_xticks(np.array(scenarios)+1)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.94),ncol=4,fontsize=8)
    figures.append((fig,'02_final_by_scenario','Kết quả theo từng môi trường',
                    'Mỗi điểm là trung bình 3 seed tối ưu trên cùng một ma trận đóng băng. Các điểm nối theo mã môi trường chỉ giúp đọc dữ liệu; trục này không biểu diễn thời gian hay mức độ khó tăng dần.'))
    fig,axes=plt.subplots(1,2,figsize=(11.69,8.27))
    for ax,c in zip(axes,configs):
        data={r['variant']:r for r in summaries if r['scope']==c}
        order=ranking+['no_crossover_no_vnd']
        means=[data[v]['mean_degradation_pct'] for v in order]
        low=[max(0,data[v]['mean_degradation_pct']-data[v]['ci_low_pct']) for v in order]
        high=[max(0,data[v]['ci_high_pct']-data[v]['mean_degradation_pct']) for v in order]
        yy=np.arange(len(order))
        ax.errorbar(means,yy,xerr=[low,high],fmt='o',color='#0072b2',capsize=4)
        ax.set_yticks(yy,[VARIANTS[v] for v in order],fontsize=9); ax.invert_yaxis()
        ax.axvline(0,color='#555',lw=1); ax.set_title(CONFIG_LABEL[c])
        ax.set_xlabel('Degradation vs Full mmGA (%)')
    figures.append((fig,'03_paired_effects','Mức đóng góp của từng thành phần',
                    'Giá trị dương: bỏ thành phần làm makespan tăng (xấu hơn). Mỗi cặp dùng cùng ma trận, seed và quần thể đầu. Thanh ngang là khoảng bootstrap 95% trên 5 môi trường, sau khi gộp seed; chỉ mang tính thăm dò và chưa điều chỉnh so sánh nhiều giả thuyết.'))
    # Fairer post-initialization search-time view, no extrapolation beyond observed runs.
    fractions=np.linspace(0,1,101); budgets={}; time_metrics=[]
    fig,axes=plt.subplots(1,2,figsize=(11.69,8.27))
    for ax,c in zip(axes,configs):
        for s in scenarios:
            for seed in seeds:
                budgets[c,s,seed]=min(runs[c,s,seed,v]['history'][-1]['elapsed_seconds']-
                                     runs[c,s,seed,v]['history'][0]['elapsed_seconds'] for v in variants)
        for v,style in zip(variants,STYLES):
            scenario_curves=[]
            for s in scenarios:
                curves=[]
                for seed in seeds:
                    p=runs[c,s,seed,v]; h=p['history']
                    tt=np.array([r['elapsed_seconds']-h[0]['elapsed_seconds'] for r in h])
                    yy=np.array([r['makespan_s'] for r in h])
                    query=fractions*budgets[c,s,seed]
                    ix=np.searchsorted(tt,query,side='right')-1
                    vals=100*(1-yy[np.maximum(ix,0)]/p['row']['initial_makespan_s'])
                    curves.append(vals)
                    time_metrics.append(dict(config=c,scenario_id=s,seed=seed,variant=v,
                                             common_search_budget_s=budgets[c,s,seed],
                                             makespan_at_common_time_s=float(yy[ix[-1]]),
                                             improvement_at_common_time_pct=float(vals[-1])))
                scenario_curves.append(np.mean(curves,axis=0))
            ax.plot(fractions,np.mean(scenario_curves,axis=0),label=VARIANTS[v],color=COLORS[v],ls=style)
        bs=[budgets[c,s,seed] for s in scenarios for seed in seeds]
        ax.set_title(CONFIG_LABEL[c]+f'\nCommon budget median: {np.median(bs):.1f} s')
        ax.set_xlabel('Fraction of pair-specific common search-time budget')
        ax.set_ylabel('Improvement over initial best (%)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.94),ncol=4,fontsize=8)
    figures.append((fig,'04_common_time','Đối chiếu theo ngân sách thời gian chung',
                    'Thời gian tìm kiếm tính sau khi khởi tạo xong. Trong mỗi cặp môi trường/seed, mọi biến thể nhận cùng ngân sách bằng thời gian tìm kiếm ngắn nhất trong 8 bản. Dùng giá trị ghi nhận gần nhất trước mốc, không nội suy lợi ích tương lai. Chạy 4 tiến trình đồng thời nên thời gian chỉ là đối chiếu thăm dò.'))
    write_csv(root/'common_time_results.csv',time_metrics)
    # Interaction of mEAX and the whole VND block, with matched seeds.
    interactions=[]
    for c,s,seed in blocks:
        get=lambda v:runs[c,s,seed,v]['row']['makespan_s']
        full=get('full')
        with_vnd=100*(get('no_crossover')-full)/full
        without_vnd=100*(get('no_crossover_no_vnd')-get('no_vnd'))/full
        interactions.append(dict(config=c,scenario_id=s,seed=seed,
                                 crossover_effect_with_vnd_pct=with_vnd,
                                 crossover_effect_without_vnd_pct=without_vnd,
                                 interaction_pp=without_vnd-with_vnd))
    write_csv(root/'interaction.csv',interactions)
    fig,axes=plt.subplots(1,2,figsize=(11.69,8.27))
    for ax,c in zip(axes,configs):
        for field,label,color in [('crossover_effect_with_vnd_pct','mEAX effect with VND','#0072b2'),
                                  ('crossover_effect_without_vnd_pct','mEAX effect without VND','#d1495b')]:
            yy=[np.mean([r[field] for r in interactions if r['config']==c and r['scenario_id']==s]) for s in scenarios]
            ax.plot(np.array(scenarios)+1,yy,marker='o',label=label,color=color)
        ax.axhline(0,color='#777',lw=1); ax.set_title(CONFIG_LABEL[c]); ax.set_xlabel('Frozen scenario (1-based)')
        ax.set_ylabel('Increase when mEAX is removed (% of Full cost)'); ax.set_xticks(np.array(scenarios)+1)
        ax.legend(fontsize=8)
    figures.append((fig,'05_crossover_vnd_interaction','Lai ghép có phụ thuộc vào VND không?',
                    'Đường xanh: (No mEAX - Full)/Full. Đường đỏ: (No mEAX + no VND - No VND)/Full. Dương nghĩa là lai ghép có lợi trong ngữ cảnh đó. Đây là hiệu ứng theo cấu hình loại bỏ đang dùng, không phải phép đo riêng từng lần lai ghép.'))
    # Compact results table includes actual runtime and native routing workload.
    fig,ax=plt.subplots(figsize=(11.69,8.27)); ax.axis('off')
    columns=['Variant','20n: makespan','40n: makespan','Δ vs Full (%)','95% cluster CI','Time (s)','Native calls']
    cells=[]
    for v in ['full',*ranking,'no_crossover_no_vnd']:
        p=pooled[v]
        means=[next(r for r in summaries if r['scope']==c and r['variant']==v)['mean_makespan_s'] for c in configs]
        cells.append([VARIANTS[v],*[f'{x:.1f}' for x in means],f'{p["mean_degradation_pct"]:+.2f}',
                      f'[{p["ci_low_pct"]:+.2f}, {p["ci_high_pct"]:+.2f}]',f'{p["mean_runtime_s"]:.1f}',f'{p["mean_native_calls"]:.0f}'])
    table=ax.table(cellText=cells,colLabels=columns,cellLoc='center',loc='center',colWidths=[.2,.14,.14,.13,.17,.1,.12])
    table.auto_set_font_size(False); table.set_fontsize(8.7); table.scale(1,2.5)
    for (row,col),cell in table.get_celld().items():
        cell.set_edgecolor('#d9e2ec')
        if row==0: cell.set_facecolor('#102a43'); cell.set_text_props(color='white',weight='bold')
        else: cell.set_facecolor('#f0f4f8' if row%2 else 'white')
    figures.append((fig,'06_summary_table','Bảng tổng hợp kết quả thực chạy',
                    'Makespan tính bằng giây và lấy trung bình các lượt trong từng cấu hình. Δ là trung bình tỷ lệ chênh lệch ghép cặp, không phải tỷ lệ của hai trung bình makespan. Time và Native calls là trung bình 30 lượt/biến thể. Khoảng tin cậy gộp 10 môi trường, mỗi môi trường đã gộp 3 seed.'))
    for fig,name,title,caption in figures:
        fig.suptitle(title,fontsize=17,weight='bold',color='#102a43',y=.975)
        fig.text(.065,.035,'\n'.join(textwrap.wrap(caption,width=133)),fontsize=9,color='#334e68',va='bottom')
        fig.subplots_adjust(top=.86,bottom=.19,wspace=.5 if name=='03_paired_effects' else .28,hspace=.4)
        fig.savefig(plots/f'{name}.png',dpi=180)
        fig.savefig(plots/f'{name}.svg')
    total=len(runs)
    cross=pooled['no_crossover']; vnd=pooled['no_vnd']
    cross_rank=ranking.index('no_crossover')+1
    ci=lambda p:f'[{p["ci_low_pct"]:+.2f}; {p["ci_high_pct"]:+.2f}]%'
    verdict=(f'Lai ghép đứng đầu về mức suy giảm trung bình khi bị loại bỏ trong 6 thành phần được thử.'
             if cross_rank==1 else f'Lai ghép đứng thứ {cross_rank}/6 theo suy giảm trung bình; thành phần đứng đầu là {VARIANTS[lead]}.')
    report=root/'ABLATION_STUDY_mmGA.pdf'
    with PdfPages(report) as pdf:
        page_text(pdf,'ABLATION STUDY - mmGA','Phân tích thành phần trên dữ liệu đóng băng | Báo cáo thực nghiệm',[
            ('Câu hỏi nghiên cứu','Thành phần nào đóng góp nhiều nhất cho mmGA hiện tại? Giả thuyết cần kiểm chứng là lai ghép Directed-mEAX giữ và tái tổ hợp cấu trúc tuyến tốt nên có đóng góp lớn nhất. VND được xét như một khối duy nhất, không tách từng lân cận.'),
            ('Thiết kế',f'{total} lượt = 8 biến thể × 2 cấu hình × 5 môi trường × 3 seed (42, 43, 44). Mỗi lượt: quần thể 100, 150 vòng chọn cặp bố mẹ; LKH thường và elite đều 2 lần. Cấu hình: 20 sensor/4 AUV và 40 sensor/5 AUV. Dùng 5 ma trận đầu của mỗi bộ dữ liệu seed45 hiện có, không sinh lại môi trường.'),
            ('Kiểm soát công bằng','Mỗi nhóm 8 bản có cùng SHA-256 ma trận, cùng danh sách phân công khởi tạo và cùng makespan ban đầu. Kết quả lưu riêng cho mọi lượt. Cùng seed không có nghĩa các bản dùng cùng chuỗi ngẫu nhiên về sau: bỏ toán tử làm thay đổi số lần rút ngẫu nhiên.'),
            ('Phạm vi mục tiêu','Minimize makespan của các tuyến có hướng khép kín về depot. Thí nghiệm này đánh giá mmGA trên mục tiêu ghé tâm sensor; không áp dụng hậu xử lý bán kính truyền thông. Bán kính là một tầng riêng, không được suy diễn kết quả của nó từ ablation này.'),
            ('Kết quả nổi bật',verdict+f' Bỏ mEAX: chênh lệch {cross["mean_degradation_pct"]:+.2f}%, CI bootstrap {ci(cross)}. Bỏ toàn bộ VND: {vnd["mean_degradation_pct"]:+.2f}%, CI {ci(vnd)}. Đây là kết quả thăm dò trên 10 môi trường, chưa phải kết luận phổ quát.')])
        page_text(pdf,'Các biến thể và ngân sách','Giữ thuật toán gốc; dùng lớp con chuyên biệt cho ablation',[
            ('Full mmGA','Directed-mEAX, đột biến đoạn, VND liên tuyến, LKH, tournament size 5, restart khi đình trệ 30 vòng, và survivor có điểm đa dạng. Elite ejection-chain mặc định bằng 0 ở tất cả các bản; không đánh giá một thành phần vốn đang tắt.'),
            ('No mEAX','Bỏ thao tác ghép cạnh và repair của lai ghép. Hai bố mẹ nguyên trạng đi tiếp qua pipeline đột biến và tìm kiếm cục bộ. Quy tắc gốc ép đột biến cho cá thể trùng quần thể vẫn giữ. Vì vậy đây là baseline tìm kiếm bằng đột biến/VND/restart, không phải chỉ lặp lại nghiệm bố mẹ.'),
            ('No mutation / No VND','No mutation tắt cả đột biến theo xác suất lẫn đột biến bắt buộc. No VND bỏ toàn bộ 5 lân cận ở pipeline sinh con và ở restart; mọi lời gọi VND được bypass. LKH trong từng tuyến vẫn giữ để so sánh khả năng phân công/tái tổ hợp, không gộp hai loại tìm kiếm cục bộ vào một nhãn.'),
            ('Ba biến thể còn lại','No restart: ngưỡng đình trệ lớn hơn tổng ngân sách vòng lặp. No diversity rank: survivor chỉ dùng chất lượng, vẫn giữ loại bản sao và elitism. Random parents: thay tournament bằng chọn ngẫu nhiên hai cá thể. Bản kết hợp No mEAX + no VND kiểm tra tương tác của hai khối.'),
            ('Ngân sách và diễn giải','150 vòng là 150 lần chọn cặp, không phải 150 thế hệ thay toàn bộ quần thể. Số con thực tế có thể khác giữa các bản, tối đa gamma=2 ở lai ghép. Thời gian, số lần gọi LKH và cấu hình đều được báo cáo. Không kết luận tốc độ tuyệt đối từ các tiến trình chạy đồng thời.')])
        for fig,_,_,_ in figures: pdf.savefig(fig); plt.close(fig)
        parts=[]
        for v in ranking:
            p=pooled[v]
            parts.append(f'{VARIANTS[v]}: {p["mean_degradation_pct"]:+.2f}%, CI {ci(p)}; '
                         f'xấu/hòa/tốt hơn Full: {p["worse_runs"]}/{p["tied_runs"]}/{p["better_runs"]} lượt.')
        page_text(pdf,'Nhận xét từ số liệu','Mức chênh lệch là của ablation đang dùng, không phải điểm mạnh tuyệt đối',[
            ('Xếp hạng mô tả','\n'.join(parts)),
            ('Đánh giá giả thuyết lai ghép',verdict+' Tuy nhiên, không thể suy từ cấu trúc toán tử rằng nó chắc chắn mạnh nhất: VND và restart có thể sửa các phân công kém hoặc duy trì khám phá. Giả thuyết phải theo số liệu, kể cả khi kết quả trái kỳ vọng ban đầu.'),
            ('Cách đọc khoảng tin cậy','Bootstrap 20.000 lần trên đơn vị môi trường sau khi gộp 3 seed; không coi 30 lượt là 30 môi trường độc lập. Mỗi cấu hình chỉ có 5 môi trường nên độ bất định còn lớn. CI chưa điều chỉnh nhiều so sánh; không dùng bảng này để tuyên bố kiểm định ý nghĩa thống kê cho mọi thành phần.'),
            ('Nguyên nhân và giới hạn','Đường hội tụ tốt hơn có thể do tương tác giữa tái tổ hợp, đột biến, VND và restart. Ablation một khối đo đóng góp có điều kiện khi các khối khác còn bật. Nó không chứng minh chất lượng của từng con mEAX hoặc cơ chế bảo toàn cạnh; muốn giải thích cơ chế cần log thêm mức giữ cạnh và chất lượng con trước/sau từng toán tử.')])
        inter_by_config={c:float(np.mean([r['interaction_pp'] for r in interactions if r['config']==c])) for c in configs}
        time_text=[]
        for c in configs:
            vals={v:np.mean([r['improvement_at_common_time_pct'] for r in time_metrics if r['config']==c and r['variant']==v]) for v in variants}
            best=max(vals,key=vals.get)
            time_text.append(f'{CONFIG_LABEL[c]}: tốt nhất theo cải thiện trung bình ở mốc thời gian chung là {VARIANTS[best]} ({vals[best]:.2f}%).')
        page_text(pdf,'Kết luận và cách tái lập','Đủ để định hướng vòng nghiên cứu tiếp theo; cần mở rộng trước khi công bố',[
            ('Tương tác lai ghép - VND','Hiệu ứng loại mEAX khi không có VND trừ hiệu ứng khi có VND (điểm phần trăm so với Full): '+ '; '.join(f'{CONFIG_LABEL[c]}: {inter_by_config[c]:+.2f}' for c in configs)+'. Dương nghĩa là mất mEAX gây hại nhiều hơn khi VND đã bị tắt; âm nghĩa ngược lại. Đây là tương tác mô tả trên các lượt ghép cặp.'),
            ('Đối chiếu thời gian',' '.join(time_text)+' Ngân sách được cắt theo bản nhanh nhất trong mỗi cặp; khởi tạo được loại khỏi trục này nhưng vẫn nằm trong runtime toàn lượt. Thời gian bị ảnh hưởng bởi tranh chấp CPU giữa 4 worker.'),
            ('Bước nghiên cứu nên làm','Mở rộng số môi trường độc lập và kích thước bài toán; xác nhận dưới ngân sách thời gian hoặc số lần đánh giá bằng nhau. Dùng ablation này chọn giả thuyết, sau đó kiểm chứng trên tập môi trường mới để tránh chọn kết luận theo chính tập đã quan sát.'),
            ('Chạy lại từ thư mục dự án','Chạy scripts/run_mmga_ablation.py với --scenarios 5 --seeds 42 43 44 --workers 4. Chạy scripts/create_mmga_ablation_report.py sau khi đủ kết quả. Runner có resume và từ chối ghép kết quả khác cấu hình/source hash. Chỉ định --output mới nếu thay code hay tham số.'),
            ('Dữ liệu kiểm chứng','run_config.json: tham số và source hashes. runs/: nghiệm, lịch sử, audit LKH, số lời gọi toán tử. results.csv, paired_effects.csv, summary.csv, convergence.csv, common_time_results.csv, interaction.csv: số liệu tái lập. plots/: ảnh PNG và SVG. Snapshot source nằm trong archive/experiment_snapshots/mmga_ablation/.')])
    stats=dict(total_runs=total,instances=len(configs)*len(scenarios),environment_clusters=len(scenarios),seeds=seeds,
               pooled_summary=pooled,ranking=ranking,crossover_rank=cross_rank,
               interaction_by_config_pp=inter_by_config,verdict=verdict,
               report=str(report.resolve()))
    (root/'findings.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(stats,indent=2,ensure_ascii=False))
    # Render every page with PyMuPDF; contact sheet is visually reviewed separately.
    import fitz
    doc=fitz.open(report)
    titles=['Thi?t k? th?c nghi?m','C?c bi?n th?',*[item[2] for item in figures],'Nh?n x?t t? s? li?u','K?t lu?n v? t?i l?p']
    doc.set_toc([[1,title,i+1] for i,title in enumerate(titles)])
    doc.set_metadata({'title':'Ablation study mmGA', 'subject':'Paired component ablation on frozen center-routing instances', 'author':'mmGA experiment pipeline'})
    for i,page in enumerate(doc):
        page.insert_text((page.rect.width-66,page.rect.height-17),f'{i+1} / {len(doc)}',fontsize=8,color=(.32,.43,.53))
    doc.saveIncr()
    preview=root/'previews'; preview.mkdir(exist_ok=True)
    for i,page in enumerate(doc):
        assert len(page.get_text())>100
        page.get_pixmap(matrix=fitz.Matrix(1.1,1.1)).save(preview/f'page_{i+1:02d}.png')
    print(f'PDF verified and rendered: {len(doc)} pages')


if __name__=='__main__':
    main()
