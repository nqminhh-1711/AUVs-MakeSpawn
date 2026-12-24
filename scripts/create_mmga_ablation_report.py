"""Vietnamese report for the requested single-instance 40-sensor/10-AUV ablation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
import argparse
import csv
import json
import textwrap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pymupdf as fitz
from mmga_ablation import VARIANTS
from project_paths import RESULT_DIR

COLORS=dict(zip(VARIANTS,['#102a43','#d1495b','#e69f00','#0072b2','#009e73','#a663cc','#7c6f64','#cc79a7']))
STYLES=['-','--','-.',':','--','-.',':','--']
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':10,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.grid':True,'grid.alpha':.18,'figure.facecolor':'white'})


def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def text_page(pdf,title,subtitle,sections):
    fig=plt.figure(figsize=(8.27,11.69))
    fig.text(.085,.945,title,fontsize=19,weight='bold',color='#102a43',va='top')
    fig.text(.085,.905,subtitle,fontsize=10,color='#526777',va='top')
    y=.86
    for heading,body in sections:
        fig.text(.085,y,heading,fontsize=12,weight='bold',color='#0072b2',va='top'); y-=.029
        lines=[]
        for paragraph in body.split('\n'): lines.extend(textwrap.wrap(paragraph,width=91) or [''])
        fig.text(.085,y,'\n'.join(lines),fontsize=10.1,linespacing=1.52,va='top',color='#243b53')
        y-=len(lines)*.0185+.025
    if y<.05: raise RuntimeError(f'Overflow on page {title}: {y}')
    fig.text(.085,.035,'mmGA | 40 sensors / 10 AUVs | Single frozen instance | 24-12-2026',fontsize=8,color='#627d98')
    pdf.savefig(fig); plt.close(fig)


def finish(fig,title,caption,path):
    fig.suptitle(title,fontsize=17,weight='bold',color='#102a43',y=.975)
    fig.text(.065,.035,'\n'.join(textwrap.wrap(caption,width=133)),fontsize=9,color='#334e68',va='bottom')
    fig.subplots_adjust(top=.86,bottom=.2,wspace=.34,hspace=.42)
    fig.savefig(path.with_suffix('.png'),dpi=180)
    fig.savefig(path.with_suffix('.svg'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=RESULT_DIR/'mmga_ablation_40n_10a')
    root=parser.parse_args().input
    manifest=json.loads((root/'run_config.json').read_text(encoding='utf-8'))
    assert manifest['configs']==['40n_10a'] and manifest['scenarios']==[0]
    seeds=manifest['seeds']; variants=list(VARIANTS)
    runs={}; rows=[]; convergence=[]
    for seed in seeds:
        for v in variants:
            p=root/'runs/40n_10a/scenario_0000'/f'seed_{seed}'/v/'solution.json'
            d=json.loads(p.read_text(encoding='utf-8')); assert d['run_hash']==manifest['run_hash']
            r=d['row']; runs[seed,v]=d; rows.append(r)
            assert len(d['history'])==manifest['iterations']+1
            assert all(a['makespan_s']>=b['makespan_s']-1e-8 for a,b in zip(d['history'],d['history'][1:]))
            assert sorted(n for route in d['routes'] for n in route)==list(range(1,41))
            assert len(d['routes'])==10
            calls=d['operator_calls']
            if v in ('no_vnd','no_crossover_no_vnd'): assert calls['vnd']==0
            if v in ('no_crossover','no_crossover_no_vnd'): assert calls['crossover']==0
            if v=='no_mutation': assert calls['mutation']==0
            if v=='no_restart': assert r['restarts']==0
            for h in d['history']: convergence.append(dict(seed=seed,variant=v,**h))
        for field in ['initial_population_sha256','matrix_sha256','initial_makespan_s']:
            assert len({runs[seed,v]['row'][field] for v in variants})==1
    assert len({r['matrix_sha256'] for r in rows})==1
    effects=[]; summary=[]
    for seed in seeds:
        full=runs[seed,'full']['row']['makespan_s']
        for v in variants:
            r=runs[seed,v]['row']
            effects.append(dict(seed=seed,variant=v,makespan_s=r['makespan_s'],
                                full_makespan_s=full,degradation_pct=100*(r['makespan_s']/full-1)))
    for v in variants:
        rr=[runs[seed,v]['row'] for seed in seeds]
        ee=np.array([r['degradation_pct'] for r in effects if r['variant']==v])
        cc=np.array([r['makespan_s'] for r in rr])
        summary.append(dict(variant=v,label=VARIANTS[v],n_optimizer_seeds=len(seeds),n_physical_instances=1,
                            mean_makespan_s=float(cc.mean()),sd_makespan_s=float(cc.std(ddof=1)),
                            mean_degradation_pct=float(ee.mean()),sd_degradation_pct=float(ee.std(ddof=1)),
                            mean_improvement_pct=float(np.mean([r['improvement_pct'] for r in rr])),
                            mean_runtime_s=float(np.mean([r['runtime_s'] for r in rr])),
                            mean_native_calls=float(np.mean([r['native_calls'] for r in rr])),
                            worse=int((ee>1e-8).sum()),tied=int((abs(ee)<=1e-8).sum()),better=int((ee < -1e-8).sum())))
    stats={r['variant']:r for r in summary}
    singles=[v for v in variants if v not in ('full','no_crossover_no_vnd')]
    rank=sorted(singles,key=lambda v:stats[v]['mean_degradation_pct'],reverse=True)
    cross_rank=rank.index('no_crossover')+1; leader=rank[0]
    plots=root/'plots'; plots.mkdir(exist_ok=True)
    figures=[]; x=np.arange(manifest['iterations']+1)
    fig,axes=plt.subplots(2,2,figsize=(11.69,8.27))
    for ax,seed in zip(axes.flat,seeds):
        for v,style in zip(variants,STYLES):
            h=runs[seed,v]['history']; ax.plot(x,[r['makespan_s'] for r in h],label=VARIANTS[v],color=COLORS[v],ls=style,lw=2 if v=='full' else 1.3)
        ax.set_title(f'Optimizer seed {seed}'); ax.set_ylabel('Best makespan (s)'); ax.set_xlabel('Parent-pair iteration')
    ax=axes.flat[-1]
    for v,style in zip(variants,STYLES):
        curves=np.array([[100*(1-h['makespan_s']/runs[seed,v]['row']['initial_makespan_s']) for h in runs[seed,v]['history']] for seed in seeds])
        ax.plot(x,curves.mean(0),label=VARIANTS[v],color=COLORS[v],ls=style,lw=2 if v=='full' else 1.3)
    ax.set_title('Mean over 3 optimizer seeds'); ax.set_ylabel('Improvement from initial best (%)'); ax.set_xlabel('Parent-pair iteration')
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.94),ncol=4,fontsize=8)
    title='Hội tụ mmGA - 40 sensor / 10 AUV'
    caption='Ba ô đầu là lịch sử best-so-far từng seed; ô cuối là cải thiện tương đối trung bình so với khởi tạo của cùng seed. Các đường chồng nhau nghĩa là chất lượng ghi nhận bằng nhau. 150 vòng là số lần chọn cặp bố mẹ, không phải 150 thế hệ thay toàn bộ quần thể.'
    finish(fig,title,caption,plots/'01_convergence'); figures.append((fig,title))
    fig,axes=plt.subplots(1,2,figsize=(11.69,8.27))
    for v,style in zip(variants,STYLES):
        if v=='full': continue
        yy=[next(r['degradation_pct'] for r in effects if r['seed']==seed and r['variant']==v) for seed in seeds]
        axes[0].plot(seeds,yy,label=VARIANTS[v],marker='o',ls=style,color=COLORS[v])
    axes[0].axhline(0,color='#777',lw=1); axes[0].set_xticks(seeds); axes[0].set_xlabel('Optimizer seed'); axes[0].set_ylabel('Degradation vs Full mmGA (%)'); axes[0].set_title('Paired effect at iteration 150')
    order=rank+['no_crossover_no_vnd']; yy=np.arange(len(order))
    axes[1].errorbar([stats[v]['mean_degradation_pct'] for v in order],yy,
                     xerr=[stats[v]['sd_degradation_pct'] for v in order],fmt='o',capsize=4,color='#0072b2')
    axes[1].set_yticks(yy,[VARIANTS[v] for v in order],fontsize=8); axes[1].invert_yaxis(); axes[1].axvline(0,color='#777',lw=1); axes[1].set_xlabel('Mean paired degradation (%) ± 1 SD'); axes[1].set_title('Variability over 3 optimizer seeds')
    axes[0].legend(fontsize=8,loc='best')
    title='Đóng góp thành phần trên đúng một ma trận'
    caption='Dương: loại bỏ thành phần làm makespan xấu hơn; âm: bản loại bỏ tốt hơn Full. Thanh ngang là ±1 độ lệch chuẩn qua 3 seed tối ưu, KHÔNG phải khoảng tin cậy giữa các môi trường. Không kiểm định ý nghĩa thống kê hoặc suy rộng từ một ma trận.'
    finish(fig,title,caption,plots/'02_component_effects'); figures.append((fig,title))
    # Common observed search-time budget per seed, excluding initialization.
    common={}; time_rows=[]; fractions=np.linspace(0,1,101)
    for seed in seeds:
        common[seed]=min(runs[seed,v]['history'][-1]['elapsed_seconds']-runs[seed,v]['history'][0]['elapsed_seconds'] for v in variants)
    fig,axes=plt.subplots(1,2,figsize=(11.69,8.27))
    for v,style in zip(variants,STYLES):
        curves=[]
        for seed in seeds:
            p=runs[seed,v]; h=p['history']; tt=np.array([r['elapsed_seconds']-h[0]['elapsed_seconds'] for r in h]); yy=np.array([r['makespan_s'] for r in h])
            ix=np.maximum(0,np.searchsorted(tt,fractions*common[seed],side='right')-1)
            curves.append(100*(1-yy[ix]/p['row']['initial_makespan_s']))
            time_rows.append(dict(seed=seed,variant=v,common_search_budget_s=common[seed],
                                  makespan_at_common_time_s=float(yy[ix[-1]]),improvement_pct=float(curves[-1][-1])))
        axes[0].plot(fractions,np.mean(curves,axis=0),label=VARIANTS[v],color=COLORS[v],ls=style)
        axes[1].plot(seeds,[runs[seed,v]['row']['runtime_s'] for seed in seeds],marker='o',color=COLORS[v],ls=style)
    axes[0].set_xlabel('Fraction of seed-specific common search-time budget'); axes[0].set_ylabel('Mean improvement from initial best (%)'); axes[0].set_title('Matched search-time view')
    axes[1].set_xlabel('Optimizer seed'); axes[1].set_xticks(seeds); axes[1].set_ylabel('Whole solver runtime (s)'); axes[1].set_title('Runtime includes initialization')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.94),ncol=4,fontsize=8)
    title='Đối chiếu chi phí tính toán'
    caption='Ngân sách chung từng seed là thời gian tìm kiếm ngắn nhất trong 8 bản sau khởi tạo: '+', '.join(f'{s}: {common[s]:.2f}s' for s in seeds)+'. Dùng step-hold tại mốc đã ghi nhận, không nhìn trước kết quả. Chạy 4 worker đồng thời nên đây là đối chiếu thăm dò; không phải benchmark tốc độ CPU riêng biệt.'
    finish(fig,title,caption,plots/'03_compute'); figures.append((fig,title))
    interactions=[]
    for seed in seeds:
        cost=lambda v:runs[seed,v]['row']['makespan_s']
        full=cost('full'); a=100*(cost('no_crossover')-full)/full; b=100*(cost('no_crossover_no_vnd')-cost('no_vnd'))/full
        interactions.append(dict(seed=seed,crossover_effect_with_vnd_pct=a,crossover_effect_without_vnd_pct=b,interaction_pp=b-a))
    fig,ax=plt.subplots(figsize=(11.69,8.27))
    ax.plot(seeds,[r['crossover_effect_with_vnd_pct'] for r in interactions],marker='o',label='mEAX effect with VND',color='#0072b2')
    ax.plot(seeds,[r['crossover_effect_without_vnd_pct'] for r in interactions],marker='o',label='mEAX effect without VND',color='#d1495b')
    ax.axhline(0,color='#777',lw=1); ax.set_xticks(seeds); ax.set_xlabel('Optimizer seed'); ax.set_ylabel('Cost increase when removing mEAX (% of Full cost)'); ax.legend()
    title='Tương tác giữa lai ghép mEAX và toàn bộ VND'
    caption='Xanh: (No mEAX - Full)/Full. Đỏ: (No mEAX + no VND - No VND)/Full. Giá trị dương nghĩa là lai ghép giúp cải thiện trong ngữ cảnh đó. Đây là so sánh các cấu hình loại bỏ, không chứng minh riêng cơ chế bảo toàn cạnh của từng lần lai ghép.'
    finish(fig,title,caption,plots/'04_interaction'); figures.append((fig,title))
    fig,ax=plt.subplots(figsize=(11.69,8.27)); ax.axis('off')
    cells=[]
    for v in ['full',*rank,'no_crossover_no_vnd']:
        p=stats[v]; cells.append([VARIANTS[v],f'{p["mean_makespan_s"]:.2f} ± {p["sd_makespan_s"]:.2f}',
                                  f'{p["mean_degradation_pct"]:+.2f} ± {p["sd_degradation_pct"]:.2f}',
                                  f'{p["mean_improvement_pct"]:.2f}',f'{p["mean_runtime_s"]:.1f}',f'{p["mean_native_calls"]:.0f}',f'{p["worse"]}/{p["tied"]}/{p["better"]}'])
    table=ax.table(cellText=cells,colLabels=['Variant','Makespan (s) ± SD','Δ vs Full (%) ± SD','Gain init (%)','Time (s)','LKH calls','Worse/Tie/Better'],cellLoc='center',loc='center',colWidths=[.19,.2,.19,.12,.09,.09,.15])
    table.auto_set_font_size(False); table.set_fontsize(8); table.scale(1,2.5)
    for (row,col),cell in table.get_celld().items():
        cell.set_edgecolor('#d9e2ec'); cell.set_facecolor('#102a43' if row==0 else '#f0f4f8' if row%2 else 'white')
        if row==0: cell.set_text_props(color='white',weight='bold')
    title='Bảng tổng hợp 24 lượt thực chạy'
    caption='Mỗi dòng tổng hợp 3 seed tối ưu trên cùng một ma trận 40 sensor/10 AUV. SD là độ lệch chuẩn mẫu giữa seed. Δ là trung bình tỷ lệ chênh lệch ghép cặp; dương là xấu hơn Full. Worse/Tie/Better đếm số seed so với Full; không phải kiểm định thống kê.'
    finish(fig,title,caption,plots/'05_summary'); figures.append((fig,title))
    cross=stats['no_crossover']; vnd=stats['no_vnd']
    component_names={'no_vnd':'VND','no_crossover':'lai ghép mEAX','no_mutation':'đột biến',
                     'no_restart':'restart','no_diversity':'tiêu chí đa dạng',
                     'random_parents':'tournament selection'}
    verdict=f'Lai ghép đứng thứ {cross_rank}/6 theo mức suy giảm trung bình khi bị bỏ; khối gây suy giảm lớn nhất khi bị loại bỏ là {component_names[leader]}.'
    report=root/'ABLATION_STUDY_mmGA_40sensor_10AUV.pdf'
    with PdfPages(report) as pdf:
        text_page(pdf,'ABLATION STUDY - mmGA','40 sensor / 10 AUV | Một ma trận đóng băng | 3 seed tối ưu',[
            ('Phạm vi theo yêu cầu mới','Chỉ chạy một ma trận 40 sensor, seed môi trường 45; số AUV bằng 10. Có 24 lượt: 8 biến thể × 3 seed tối ưu (42, 43, 44), quần thể 100 và 150 vòng chọn cặp. Đợt thử hai kích thước trước đó đã dừng và không được dùng trong báo cáo này.'),
            ('Nguồn dữ liệu','Dùng arrays.npz hiện có của bộ 40 sensor/5 AUV, giữ nguyên ma trận thời gian, tọa độ sensor và hải lưu; chỉ đổi metadata số AUV thành 10. Không sinh lại môi trường. Cube 1000 m mỗi chiều, ô 100 m, vận tốc AUV 1 m/s, current_max 0,8 m/s. Bản sao dữ liệu và hash nguồn nằm trong dataset/.'),
            ('Mục tiêu và kiểm soát','Tối thiểu hóa makespan tuyến có hướng khép kín về depot, ghé tâm sensor. Không áp dụng bán kính truyền thông trong ablation này. Mọi bản cùng seed có cùng ma trận, cùng quần thể khởi tạo và cùng makespan ban đầu, đã kiểm tra bằng hash. LKH thường/elite đều 2 lần.'),
            ('Kết quả chính',verdict+f' Bỏ mEAX: {cross["mean_degradation_pct"]:+.2f}%; bỏ toàn bộ VND: {vnd["mean_degradation_pct"]:+.2f}% so với Full, trung bình ghép cặp qua 3 seed.'),
            ('Giới hạn cần giữ','Đây là thử nghiệm tạm trên đúng một bài toán. Ba seed chỉ cho biết biến thiên của bộ tối ưu trên bài toán đó; không đại diện cho ba môi trường độc lập. Không suy rộng thứ hạng thành phần hoặc tuyên bố ý nghĩa thống kê từ báo cáo này.')])
        text_page(pdf,'Các khối được loại bỏ','Giữ thuật toán gốc; chỉ dùng lớp con cho ablation',[
            ('Full mmGA','Directed-mEAX, đột biến đoạn, VND liên tuyến, LKH, tournament size 5, restart sau 30 vòng đình trệ và survivor có điểm đa dạng. Ejection-chain vốn tắt ở mọi bản (budget=0).'),
            ('No mEAX / No mutation','No mEAX bỏ ghép cạnh và repair; truyền hai bố mẹ nguyên trạng sang pipeline đột biến/VND/LKH. Giữ quy tắc ép đột biến cá thể trùng quần thể. No mutation tắt cả nhánh xác suất lẫn nhánh bắt buộc. Lai ghép không bảo đảm mỗi con đều tốt hơn bố mẹ; chất lượng còn phụ thuộc repair, đột biến và local search.'),
            ('No VND: bỏ trọn khối','Bypass toàn bộ 5 lân cận VND cả trong sinh con và restart. Không chạy ablation từng lân cận. LKH trong từng tuyến vẫn giữ ở mọi bản để tách tối ưu thứ tự tuyến khỏi VND thay đổi phân công giữa các AUV.'),
            ('No restart / No diversity / Random parents','No restart đặt ngưỡng đình trệ lớn hơn tổng vòng lặp. No diversity rank chỉ chọn survivor theo chất lượng nhưng giữ dedup và elitism. Random parents thay tournament bằng chọn ngẫu nhiên hai cá thể. Bản No mEAX + no VND dùng để xem tương tác hai khối.'),
            ('Ngân sách và tính diễn giải','Cùng 150 vòng chọn cặp không đồng nghĩa cùng số con hay cùng số lần đánh giá. Cùng seed không bảo đảm cùng chuỗi ngẫu nhiên sau khi bỏ toán tử. Có đối chiếu theo thời gian chung và số lời gọi LKH, nhưng chạy 4 worker đồng thời gây tranh chấp CPU nên thời gian mang tính thăm dò.')])
        for fig,_ in figures: pdf.savefig(fig); plt.close(fig)
        lines=[]
        for v in rank:
            p=stats[v]; lines.append(f'{VARIANTS[v]}: {p["mean_degradation_pct"]:+.2f}% ± {p["sd_degradation_pct"]:.2f}% SD; xấu/hòa/tốt hơn Full: {p["worse"]}/{p["tied"]}/{p["better"]}.')
        best_time=max(variants,key=lambda v:np.mean([r['improvement_pct'] for r in time_rows if r['variant']==v]))
        text_page(pdf,'Nhận xét và kết luận','Thứ hạng mô tả trên một ma trận, không phải kết luận phổ quát',[
            ('Đóng góp theo kết quả cuối','\n'.join(lines)),
            ('Giả thuyết lai ghép mạnh nhất',verdict+' Các số liệu mô tả mức đóng góp có điều kiện khi những khối khác còn bật. Việc lai ghép thao tác trực tiếp trên cấu trúc tuyến tốt là một cơ chế hợp lý, nhưng chưa đủ để chứng minh nó có đóng góp lớn nhất.'),
            ('Thời gian và tương tác',f'Ở mốc ngân sách tìm kiếm chung, bản có cải thiện trung bình tốt nhất là {VARIANTS[best_time]}. Hiệu ứng bỏ mEAX khi không có VND trừ hiệu ứng khi có VND là {np.mean([r["interaction_pp"] for r in interactions]):+.2f} điểm phần trăm. Đường tương tác cho biết hiệu quả lai ghép có thay đổi theo sự hiện diện của VND; không phải bằng chứng riêng về từng toán tử con.'),
            ('Tái lập và bước tiếp theo','Chạy scripts/run_mmga_ablation.py --configs 40n_10a --scenarios 1 --seeds 42 43 44 --workers 4; sau đó scripts/create_mmga_ablation_report.py. JSON từng lượt, CSV tổng hợp, hash, audit LKH và source snapshot được giữ lại. Trước khi dùng cho công bố, cần mở rộng các ma trận môi trường mới và kiểm soát ngân sách tính toán.')])
    write_csv(root/'results.csv',rows); write_csv(root/'summary.csv',summary); write_csv(root/'paired_effects.csv',effects)
    write_csv(root/'convergence.csv',convergence); write_csv(root/'common_time_results.csv',time_rows); write_csv(root/'interaction.csv',interactions)
    findings=dict(total_runs=len(rows),physical_instances=1,n_sensors=40,n_auvs=10,optimizer_seeds=seeds,
                  ranking=rank,crossover_rank=cross_rank,verdict=verdict,summary=stats,report=str(report.resolve()))
    (root/'findings.json').write_text(json.dumps(findings,ensure_ascii=False,indent=2),encoding='utf-8')
    doc=fitz.open(report)
    titles=['Thiết kế thực nghiệm','Các biến thể',*[title for _,title in figures],'Nhận xét và kết luận']
    doc.set_toc([[1,title,i+1] for i,title in enumerate(titles)])
    doc.set_metadata({'title':'Ablation mmGA - 40 sensors - 10 AUVs','author':'mmGA experiment pipeline'})
    for i,page in enumerate(doc): page.insert_text((page.rect.width-66,page.rect.height-17),f'{i+1} / {len(doc)}',fontsize=8,color=(.32,.43,.53))
    doc.saveIncr(); previews=root/'previews'; previews.mkdir(exist_ok=True)
    for i,page in enumerate(doc):
        assert len(page.get_text())>100
        page.get_pixmap(matrix=fitz.Matrix(1.1,1.1)).save(previews/f'page_{i+1:02d}.png')
    print(json.dumps(findings,ensure_ascii=False,indent=2)); print('PDF rendered:',len(doc),'pages')


if __name__=='__main__': main()
