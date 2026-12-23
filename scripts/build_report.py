"""Build the editable Chinese report from measured experiment summaries.

Run with the bundled PDF Python (reportlab required).
No table has fallback or invented experiment values.
"""
from pathlib import Path
import json
import re
import subprocess
import os
import hashlib
import itertools
from xml.sax.saxutils import escape
import sys
local_deps=Path(__file__).resolve().parents[3]/'.report_deps'
if local_deps.is_dir():
    sys.path.append(str(local_deps))
from reportlab.graphics.shapes import Drawing, Rect, Line, String
from reportlab.graphics import renderPDF, renderSVG
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'report'
OUT.mkdir(exist_ok=True)
summary=json.loads((ROOT/'results/summary.json').read_text(encoding='utf8'))
stats=json.loads((ROOT/'results/dataset_statistics.json').read_text(encoding='utf8'))
audit=json.loads((ROOT/'results/data_audit.json').read_text(encoding='utf8'))
metadata=json.loads((OUT/'metadata.json').read_text(encoding='utf8'))
rows=summary['aggregate']
DATASETS=['Grocery_and_Gourmet_Food','MovieLens_1M']
MODELS=['SASRec','GRU4Rec','PAtt']


def get(dataset,model):
    return next(r for r in rows if r['dataset']==dataset and r['model']==model)


def chart():
    """Standard static bar chart, starting at zero; error bars are seed SD."""
    d=Drawing(620,260)
    colors=['#6b7280','#7da5b2','#284c73']
    from reportlab.lib.colors import HexColor
    for group,dataset in enumerate(DATASETS):
        x0=40+group*310; y0=45; w=255; h=170
        maximum=max(get(dataset,m)['NDCG@10_mean']+get(dataset,m)['NDCG@10_std'] for m in MODELS)
        ymax=(int(maximum*10)+2)/10
        for tick in range(5):
            value=ymax*tick/4; y=y0+h*tick/4
            d.add(Line(x0,y,x0+w,y,strokeColor=HexColor('#dddddd'),strokeWidth=0.5))
            d.add(String(x0-6,y-3,f'{value:.2f}',textAnchor='end',fontSize=8))
        d.add(String(x0+w/2,238,'Grocery' if group==0 else 'MovieLens-1M',textAnchor='middle',fontSize=12))
        for j,model in enumerate(MODELS):
            r=get(dataset,model); mu=r['NDCG@10_mean']; sd=r['NDCG@10_std']
            x=x0+25+j*77; y=y0+mu/ymax*h
            d.add(Rect(x,y0,42,mu/ymax*h,fillColor=HexColor(colors[j]),strokeColor=None))
            mid=x+21; lo=y0+(mu-sd)/ymax*h; hi=y0+(mu+sd)/ymax*h
            d.add(Line(mid,lo,mid,hi,strokeWidth=1))
            d.add(Line(mid-5,lo,mid+5,lo,strokeWidth=1))
            d.add(Line(mid-5,hi,mid+5,hi,strokeWidth=1))
            d.add(String(mid,hi+6,f'{mu:.4f}',textAnchor='middle',fontSize=9))
            d.add(String(mid,28,model,textAnchor='middle',fontSize=9))
    renderPDF.drawToFile(d,str(OUT/'accuracy.pdf'))
    renderSVG.drawToFile(d,str(OUT/'accuracy.svg'))
    subprocess.run(['pdftoppm','-scale-to','1800','-singlefile','-png',str(OUT/'accuracy.pdf'),str(OUT/'accuracy')],check=True)


chart()
md=[]
pdfmetrics.registerFont(TTFont('Chinese',str(Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts/msyh.ttc') if os.name=='nt' else '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'))
latin_path = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
if not latin_path.exists():
    from matplotlib import get_data_path
    latin_path = Path(get_data_path())/'fonts/ttf/DejaVuSans.ttf'
pdfmetrics.registerFont(TTFont('Latin',str(latin_path)))
pdf_styles=getSampleStyleSheet()
pdf_styles.add(ParagraphStyle('CN',fontName='Chinese',fontSize=10.5,leading=16,spaceAfter=7,wordWrap='CJK',allowWidows=0,allowOrphans=0))
pdf_styles.add(ParagraphStyle('CNHeading',parent=pdf_styles['CN'],fontSize=14,leading=20,spaceBefore=13,spaceAfter=7,keepWithNext=True))
pdf_styles.add(ParagraphStyle('CNTitle',parent=pdf_styles['CN'],fontSize=17,leading=25,spaceAfter=12))
pdf_styles.add(ParagraphStyle('CNTable',parent=pdf_styles['CN'],fontSize=8,leading=12,spaceAfter=0))
pdf_styles.add(ParagraphStyle('CNEquation',parent=pdf_styles['CN'],fontSize=9.5,alignment=1))
story=[]


def rich(text):
    def font(c):
        return 'Chinese' if 0x3000<=ord(c)<=0x9fff or 0xff00<=ord(c)<=0xffef else 'Latin'
    return ''.join('<font name="'+name+'">'+escape(''.join(chars))+'</font>' for name,chars in itertools.groupby(text,key=font))


def heading(text):
    md.append('\n## '+text+'\n')
    story.append(Paragraph(rich(text),pdf_styles['CNHeading']))


def para(text,note=None):
    md.append(text+'\n')
    refs={'FN_PAPER':'1','FN_CODE':'3','FN_FRAMEWORK':'2','FN_DATA':'4'}
    suffix=f'<super><font name="Latin">[{refs[note]}]</font></super>' if note else ''
    story.append(Paragraph(rich(text)+suffix,pdf_styles['CN']))


def equation(text):
    md.append('    '+text+'\n')
    story.append(Paragraph(rich(text),pdf_styles['CNEquation']))


def table(headers,data,widths=None):
    md.append('| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |')
    md.extend('| '+' | '.join(map(str,r))+' |' for r in data)
    md.append('')
    pdfdata=[[Paragraph(rich(str(v)),pdf_styles['CNTable']) for v in r] for r in [headers]+data]
    available=A4[0]-104
    pdfwidths=[available*w/sum(widths) for w in widths] if widths else None
    pt=Table(pdfdata,colWidths=pdfwidths,repeatRows=1,hAlign='LEFT')
    pt.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E8EDF1')),('GRID',(0,0),(-1,-1),0.4,colors.HexColor('#CBD1D8')),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
    story.extend([pt,Spacer(1,8)])


title='概率注意力在序列推荐中的复现与对比实验'
md.append('# '+title+'\n')
story.append(Paragraph(rich(title),pdf_styles['CNTitle']))
story.append(Paragraph(rich('Probabilistic Attention for Sequential Recommendation'),pdf_styles['CN']))
members=metadata['members']
para('小组编号：'+str(metadata.get('group_number') if metadata.get('group_number') is not None else '待填写')+'　'+'　'.join('成员'+str(i+1)+'：'+str(m.get('name') or '待填写')+' / '+str(m.get('student_id') or '待填写') for i,m in enumerate(members)))
para('代码仓库地址：'+str(metadata.get('repository_url') or '待上传后填写真实 GitHub 或 Gitee 链接。'))
para('复现类型：基于作者开源分支的核心机制迁移；框架：ReChorus 2.0。')

heading('摘要')
para('本作业研究概率注意力能否在统一序列推荐框架下取得有竞争力的排序效果。我们依据PAtt作者公开实现，将平方查询核、二阶子式归一化和负依赖注意力迁移到ReChorus，并在完整Grocery与MovieLens-1M数据上同SASRec、GRU4Rec比较。所有主实验使用三个随机种子，按验证集NDCG@10选择模型，报告测试集均值和标准差。另以保持外层结构不变的点积注意力进行消融，检查概率模块的实际贡献。本文区分作者方法、适配修改和实测结论，同时附上训练日志、排名频数及数据指纹，使比较过程可以核查。')

heading('一、背景与研究问题')
para('序列推荐根据用户按时间排列的交互预测下一件物品。用户近期行为往往携带当前兴趣，但购买或观看记录也可能重复表达同一偏好，因此不能把历史中的每个高相似物品都视为独立证据。常见的注意力模型通过成对相关分数聚合历史，这种设计实现方便，却未直接表达某一物品对相对于整段历史的关系。课程任务要求把论文算法放入统一框架，与同类别算法在至少两个框架支持的数据集上进行比较。')
para('所选PAtt发表于KDD 2024，作者从物品子集概率刻画依赖关系，并讨论准确性与多样性。本文围绕三个可检验问题展开：作者代码中的概率注意力能否接入ReChorus；在相同候选、训练预算和选模规则下，它与现有序列模型相比表现如何；替换概率模块后，结果变化是否支持该模块的作用。由于论文全文下载端点受限，本次依据作者开源代码实施核心机制迁移，不声称逐式核验全文或重现论文全部实验表格。','FN_PAPER')

heading('二、问题建模与概率注意力')
para('设用户历史为S=(i₁,…,iₜ)，保留最近十次交互，目标是在候选集内给真实下一物品更高分。输入由物品嵌入和位置嵌入相加，再经归一化与dropout得到X。作者开源实现对线性变换后的查询向量逐元素平方，以此构造半正定Gram核。平方并不等价于高斯随机采样；这里的“概率”来自物品子集权重的归一化，而不是对注意力向量额外添加随机噪声。','FN_CODE')
equation('Q = XW + b，F = Q ⊙ Q，L = FFᵀ')
para('行列式点过程以半正定核的主子式描述集合权重。对于两个不同位置a、b，其二阶主子式为LₐₐLᵦᵦ−LₐᵦLᵦₐ；两个特征越接近线性相关，行列式越小。将这些二元权重放入同一个前缀的归一化分母，可以使一个物品对的分数受到其他历史物品对影响。实现中在二阶子矩阵对角加入ε=10⁻⁵，以减小退化矩阵带来的数值问题。')
equation('Dₐᵦ = (Lₐₐ + ε)(Lᵦᵦ + ε) − LₐᵦLᵦₐ')
equation('Zₜ = Σ₁≤a<b≤t Dₐᵦ，Aₜⱼ = −[Dₜⱼ/max(Zₜ,10⁻¹²) + 1(t=j)Lₜₜ]/√d')
para('随后对每个查询行施加因果及padding掩码，再作softmax，以X本身作为值向量聚合。聚合结果通过线性层、残差、LayerNorm和前馈网络，最后一个有效位置与候选嵌入作内积得到预测分数。负号及单点对角修正遵循作者开源实现，不能简单理解为“行列式越大就直接给越高的注意力”。稳定化后的重复索引项也不能解释为真正的二元子集概率。')
para('作者在每个有效位置分别计算正负样本的二元交叉熵，即 −log σ(s正) − log σ(−s负)。本项目为每段历史预测下一个目标，三个模型统一采用ReChorus的BPR。单负例且忽略数值截断时，损失为 −log σ(s正 − s负)。若两个分数同时加上同一个常数，BPR保持不变，原损失通常会改变。因此两种目标对分数绝对大小的约束不同。','FN_CODE')

heading('三、实现方法、改进与验证')
para('新增PAtt类继承SequentialModel，复用SeqReader生成历史位置，并复用框架Dataset构造目标与负样本；训练、早停、保存及HR/NDCG评测均调用BaseRunner。SASRec与GRU4Rec直接采用框架已有实现。选择这一接口，可以让新增模型只负责分数计算，而不另外编写一套切分和评测程序。框架的模块化设计正是课程提供的ReChorus论文强调的扩展方式。','FN_FRAMEWORK')
para('本次工程改进首先把逐物品对构造子矩阵、搬到CPU求行列式再返回GPU的循环，改写为张量解析式。二阶行列式可直接由对角外积与核元素乘积得到，避免频繁设备复制，概率权重部分的时间与存储复杂度为O(T²)，核构造为O(T²d)。其次，作者代码把展平后的一维行列式张量传入triu，不能表达合法的唯一物品对求和；本实现明确对有效位置的下三角唯一对累加，恢复可解释的归一化。')
para('第三，归一化分母按每个查询的历史前缀计算。即使因果掩码阻止了直接访问未来，如果分母仍依赖整段输入，较早位置也会间接读取后续信息；这种信息可能在多层网络中继续传播。本实现同时排除padding，并对长度为一的前缀设置安全下界，保证单样本、变长批量均能运行。作者Beauty示例将注意力权重的丢弃率设为零，与本实现一致。该示例的隐藏层丢弃率为0.4，最多训练200轮，验证和测试采用全目录排序。本文改用0.2、20轮和固定抽样候选，不能将两种协议下的数值直接对比。')
para('验证包括六项单元测试：解析行列式与显式二阶子矩阵求解一致；最终前缀分母等于唯一物品对之和；双层网络改变未来输入不影响较早输出；追加padding不改变有效输出；单样本单位置前向、反向均有限；评测并列分数采用框架的保守排名。另对两套数据检查用户覆盖、时间边界、候选合法性和重复键，并保存SHA-256指纹。最终测试指标还从保存的预测独立重算，避免报告抄录或字段混淆。')

heading('四、实验设置与数据审计')
para('Grocery使用框架直接提供的完整预处理文件。MovieLens-1M使用框架列出的公开数据源，保留评分不低于四的交互，再迭代执行用户与物品5-core过滤。用户内部按时间和原始物品编号稳定排序，最后一次为测试、倒数第二次为验证，其余用于训练。这与上游MovieLens示例的全局时间切分不同，转换脚本完整提供。各次实验没有抽取小规模用户子集。','FN_DATA')
table(['数据集','用户','物品','训练交互','验证/测试各'],[[('Grocery' if d==DATASETS[0] else 'MovieLens-1M'),stats[d]['users'],stats[d]['items'],stats[d]['train'],stats[d]['dev']] for d in DATASETS],[1.45,.75,.75,1.3,1.6])
para('验证与测试均按一个正例加九十九个负候选评测。MovieLens负候选从用户全历史未交互物品中无放回抽样，所有模型共享同一文件。序列模型自动排除无历史的首条训练交互，实际训练样本分别为107211和556274。训练期使用框架默认负采样，只排除训练中已交互物品，因此仍可能采到留出正例。测试历史可以包含已经发生的验证事件，但留出事件不作为训练正样本。不同模型的数据协议在各数据集内部保持一致。')
para('数据审计发现，Grocery验证集6336行、测试集6363行含重复负候选，占测试样本约43.3%；候选没有与用户历史重叠，验证及测试分别有54、170个正例的物品未在训练交互出现。主实验保留官方数据及重复槽位，所以HR/NDCG对应框架原始候选协议。另有部分用户切分边界时间相同，系统采用确定性行顺序，不能据此声称恢复真实事件先后。MovieLens候选不存在重复，也没有此类未见物品正例。这些事实意味着两个数据集的指标绝对值不宜直接比较，也不能把抽样排名解释为全目录检索质量。')
para('主实验各运行2026、2027、2028三个种子。嵌入维度64，最大历史10，批量512，Adam学习率0.001，权重衰减10⁻⁵，最多20轮，按框架早停规则监控验证NDCG@10（耐心值5，也检查最近五轮是否单调不增），并加载验证最优检查点。PAtt与SASRec使用单层单头；GRU隐藏维度64，上游单层GRU不实际使用dropout参数。PAtt和SASRec的dropout均设0.2。所有运行使用CPU；并发任务的总耗时只作资源记录，不用于宣称速度优势。')

heading('五、实验结果与分析')
para('表中数值为测试集三种子的均值±样本标准差；所有轮次由验证集选择。HR表示真实物品是否进入前K，NDCG进一步考虑命中位置。由于每个样本只有一个正例，HR也等于该协议下的Recall；本项目不再把二者重复列为两个独立指标。')
table(['数据集/模型','HR@5','NDCG@5','HR@10','NDCG@10'],[[('Grocery' if d==DATASETS[0] else 'ML-1M')+'/'+m]+[f"{get(d,m)[k+'_mean']:.4f}±{get(d,m)[k+'_std']:.4f}" for k in ['HR@5','NDCG@5','HR@10','NDCG@10']] for d in DATASETS for m in MODELS],[1.4,1.1,1.1,1.1,1.1])
md.append('![图1](accuracy.png)\n')
story.append(KeepTogether([Image(str(OUT/'accuracy.png'),width=490,height=205.5),Paragraph(rich('图1  测试NDCG@10均值；误差线为三个种子的样本标准差。'),pdf_styles['CN'])]))
for d in DATASETS:
    patt=get(d,'PAtt');baseline=max([get(d,m) for m in ['SASRec','GRU4Rec']],key=lambda r:r['NDCG@10_mean'])
    diff=patt['NDCG@10_mean']-baseline['NDCG@10_mean'];relative=diff/baseline['NDCG@10_mean']*100
    para(f"在{'Grocery' if d==DATASETS[0] else 'MovieLens-1M'}上，PAtt的NDCG@10为{patt['NDCG@10_mean']:.4f}，较两种基线中均值更高的{baseline['model']}（{baseline['NDCG@10_mean']:.4f}）{'增加' if diff>=0 else '下降'}{abs(diff):.4f}，相对变化{relative:+.2f}%。")
para('结果差异需要结合模型结构解释。GRU按时间递推压缩历史，SASRec通过注意力建立跨位置联系，PAtt则让二元权重受可见前缀中其他物品对影响。Grocery平均序列较短，电影序列更长，但两者都只保留十步历史，因此长序列优势受到截断。参数规模、输入归一化和前馈宽度也不完全相同，所以PAtt与SASRec间的差值不能全部归因于概率模块；下一节保持外层结构的消融提供更直接的检查。')
para('为什么Grocery上PAtt命中更多，NDCG却更低？把前十名拆开看，PAtt和SASRec落在第六至第十名的正例比例分别为9.54%和9.24%（HR@10减HR@5）。但PAtt在前五名的折损得分低约0.0030，后五名带来的额外得分只追回约0.0009。若首页只展示五件商品，排序靠前的收益更值得关注。差值均由未舍入数据计算。')
para('在MovieLens-1M上，PAtt的HR@5比SASRec高约1.11个百分点，到前十名时优势缩小至0.34个百分点。收益主要集中在前五名。PAtt的参数量为242496，SASRec为221824，前者多约9.3%，应结合相同外层结构的消融判断收益来源。')

para('按2026至2028的种子顺序，电影数据上PAtt的验证最优轮次为20、20、19，GRU4Rec均为20，SASRec为17、17、18。前两种模型多次在预算上限取得最优值，延长训练可能改变差距。三个种子的波动仅描述训练随机性，尚不足以断言差异具有统计显著性。')

heading('六、消融与候选集内覆盖分析')
para('消融将平方查询核、子式归一化及对角修正整体替换为缩放点积，保留相同的查询投影、外层网络和训练超参数。表中给出三个种子的测试NDCG@10均值和样本标准差，末列按种子2026、2027、2028依次列出PAtt减点积的差值。')
import statistics
ablation_rows=[]
observations=[]
for d in DATASETS:
    name='Grocery' if d==DATASETS[0] else 'MovieLens-1M'
    def values(runs):
        return [next(r['test']['NDCG@10'] for r in runs if r['dataset']==d and r['model']=='PAtt' and r['seed']==seed) for seed in (2026,2027,2028)]
    base,dot=values(summary['records']),values(summary['ablations'])
    diffs=[x-y for x,y in zip(base,dot)]
    def fmt(xs):
        return f'{statistics.mean(xs):.4f}±{statistics.stdev(xs):.4f}'
    ablation_rows.append([name,fmt(base),fmt(dot),' / '.join(f'{x:+.4f}' for x in diffs)])
    observations.append(f'{name}上PAtt平均差值为{statistics.mean(diffs):+.6f}，三个种子中有{sum(x>0 for x in diffs)}个高于点积')
table(['数据集','PAtt','点积消融','逐种子差值'],ablation_rows,[1.35,1.45,1.45,2.6])
para('。'.join(observations)+'。不同于直接比较SASRec，这组实验控制了前馈宽度和位置编码，但无法区分各项核运算的独立作用。原实验使用Linux，补跑的2027和2028点积模型使用Windows，PyTorch版本也不同。逐行核验确认测试用户和候选完全一致，相同种子仍不能保证跨平台随机过程一致。结果仅作描述性比较。')
table(['数据集/模型','类别数@10','目录覆盖@10'],[[('Grocery' if d==DATASETS[0] else 'ML-1M')+'/'+m,f"{get(d,m)['candidate_category_count@10_mean']:.3f}",f"{100*get(d,m)['candidate_catalog_coverage@10_mean']:.2f}%"] for d in DATASETS for m in MODELS],[2.5,1.5,1.7])
para('以电影数据为例，PAtt的目录覆盖比SASRec高2.55个百分点，单个列表平均涉及的类型却少约0.076个。这说明全体用户看到的物品范围扩大，可以与个人列表类型减少同时发生。扩展分析对各样本候选中预测最高的十个槽位先按物品去重，再统计类别并集；目录覆盖为所有测试推荐中不同物品占该数据集物品总数的比例。Grocery使用框架的单类别，电影使用多标签类型并集。类别数和目录覆盖刻画的范围不同，数值也受负采样、用户数与标签粒度影响；它们仅是候选条件下的描述统计。由于本次未接入类别感知核，也未开展全目录检索，不能用这些指标宣称复现了论文的多样性提升结论。')

heading('七、结论、局限与分工')
para('以NDCG@10为准，PAtt在电影数据上领先，在Grocery上略低于SASRec，两套数据上均优于GRU4Rec。我们将概率注意力接入ReChorus，在两套框架支持数据上与两个现有序列模型进行了可追溯比较，并增加了结构消融、数值测试和数据审计。在Grocery上，2028种子的负差几乎抵消了前两个种子的收益，单看2026会高估概率模块的效果。电影数据上三个差值均为正，但平均增益小于相对SASRec的差距，说明不能将跨模型的全部提升归功于该模块。')
para('主要局限包括无法核验受限的论文全文、未复现类别核、统一BPR与作者训练目标不同、只使用十步历史、训练预算有限，以及抽样评测对目录质量刻画不足。下一步应先取得全文逐式对照，再用类别元数据构造可验证的半正定核，开展全目录准确性与多样性联合评价，并在相同环境中重复训练、按验证集调参。每一项扩展都应保留独立配置和日志，使新增收益能够归因。')
para('小组分工（各50%）：徐颢玮负责论文方法梳理、PAtt接入、数值与因果性测试、点积消融及方法章节。姚丹妮负责数据预处理与审计、两种基线训练、指标复算、图表及实验分析章节。两人共同核对实验配置、复现差异和报告定稿。')

heading('参考文献与复现实物')
para('[1] Liu Y, Walder C, Xie L, Liu Y. Probabilistic Attention for Sequential Recommendation. KDD 2024: 1956–1967. DOI: 10.1145/3637528.3671733。')
para('[2] 王晨阳，任一，马为之，等. ReChorus：综合高效易扩展的轻量级推荐算法框架. 软件学报，2022，33(4)：1430–1438。')
para('[3] 作者代码：https://github.com/l-lyl/PAtt；框架：https://github.com/THUwangcy/ReChorus。具体提交、许可证和改动见REPRODUCTION.md。')
para('[4] GroupLens. MovieLens 1M Dataset. https://grouplens.org/datasets/movielens/1m/。')
para('复现实物：results/summary.csv与summary.json为三种子汇总；逐次.log/.json包含真实训练记录；提交包不含数据集、模型权重和逐用户预测。运行scripts/check_metrics.py可从匿名排名频数复算六项排序指标；数据审计包含切分文件指纹；README给出运行与提交步骤。')

markdown='\n'.join(md)
body_start=markdown.index('## 摘要')
body_end=markdown.index('## 参考文献与复现实物')
cjk_count=len(re.findall(r'[\u4e00-\u9fff]',markdown[body_start:body_end]))
(OUT/'报告.md').write_text(markdown,encoding='utf8')
(OUT/'word_count.json').write_text(json.dumps({'body_cjk_characters':cjk_count,'counting_scope':'摘要至结论与分工，排除封面与参考文献；保守只计汉字，不计英文、数字与标点'},ensure_ascii=False,indent=2),encoding='utf8')
print('Body Chinese characters:',cjk_count)
assert 3000<=cjk_count<=5000, f'Adjust body length: {cjk_count}'
def page_number(canvas,document):
    canvas.saveState()
    canvas.setFont('Chinese',8)
    canvas.setFillColor(colors.HexColor('#555555'))
    canvas.drawString(52,A4[1]-30,'机器学习理论课期末大作业')
    canvas.setFont('Latin',8)
    canvas.drawCentredString(A4[0]/2,28,str(document.page))
    canvas.restoreState()
SimpleDocTemplate(str(OUT/'报告.pdf'),pagesize=A4,rightMargin=52,leftMargin=52,topMargin=50,bottomMargin=45,title=title,author='、'.join(m.get('name') or '待填写' for m in members)).build(story,onFirstPage=page_number,onLaterPages=page_number)
print('PDF and editable Markdown saved:',OUT)

manifest_path=ROOT/'DELIVERY_MANIFEST.json'
manifest=json.loads(manifest_path.read_text(encoding='utf8')) if manifest_path.exists() else {}
manifest.update(completed_ablation_runs=len(summary['ablations']),group_number=metadata['group_number'], authors=members, repository=metadata['repository_url'],
                report=json.loads((OUT/'word_count.json').read_text(encoding='utf8')),
                report_pdf_sha256=hashlib.sha256((OUT/'报告.pdf').read_bytes()).hexdigest(),
                metadata_sha256=hashlib.sha256((OUT/'metadata.json').read_bytes()).hexdigest())
manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
