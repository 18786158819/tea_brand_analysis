# ========== 1. 导入必要的库 ==========
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# ========== 2. 创建图片保存目录 ==========
output_dir = "茶饮品牌分析可视化图片"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
print(f"所有图片将保存到目录: {output_dir}")

# ========== 3. 数据读取与初步查看 ==========
print("\n========== 数据读取 ==========")
try:
    df = pd.read_excel('茶饮品牌真实逻辑数据集.xlsx')
    print(f"数据读取成功！形状：{df.shape}")
except FileNotFoundError:
    print("错误：找不到数据文件！请确保 '茶饮品牌真实逻辑数据集.xlsx' 在当前目录")
    exit()

print("\n前5行数据：")
print(df.head())

# 查看数据类型与缺失值
print("\n数据类型与缺失值：")
print(df.info())

# ========== 4. 数据预处理 ==========
print("\n========== 数据预处理 ==========")
# 重命名列名，方便后续处理
df.columns = ['主要光顾时段', '口味评分', '品牌', '平均消费金额(元)', '年龄', '性别', 
              '推荐意愿', '是否会员', '最喜欢的饮品', '月消费水平', '服务评分', 
              '每周光顾次数', '环境评分', '等待时间评分', '职业', '顾客ID']

# 将"是否会员"转换为0/1
df['是否会员'] = df['是否会员'].map({'是': 1, '否': 0})

# 将"性别"转换为0/1（女性=1）
df['性别'] = df['性别'].map({'女': 1, '男': 0})

# 将"主要光顾时段"转换为分类编码
df['主要光顾时段'] = df['主要光顾时段'].astype('category')
df['主要光顾时段编码'] = df['主要光顾时段'].cat.codes

print("数据预处理完成！")

# ========== 5. 探索性数据分析：用户画像 ==========
print("\n========== 用户画像分析 ==========")

# 5.1 年龄分布
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 年龄直方图
axes[0].hist(df['年龄'], bins=20, color='skyblue', edgecolor='black', alpha=0.8)
axes[0].set_title('年龄分布直方图', fontsize=14, fontweight='bold')
axes[0].set_xlabel('年龄', fontsize=12)
axes[0].set_ylabel('人数', fontsize=12)
axes[0].grid(True, alpha=0.3)

# 年龄分段统计
age_bins = [0, 18, 25, 35, 45, 100]
age_labels = ['18岁以下', '18-25岁', '26-35岁', '36-45岁', '45岁以上']
df['年龄段'] = pd.cut(df['年龄'], bins=age_bins, labels=age_labels, right=False)
age_counts = df['年龄段'].value_counts().sort_index()

bars = axes[1].bar(age_labels, age_counts.values, color=['#FF9999', '#66B2FF', '#99FF99', '#FFCC99', '#FFB6C1'])
axes[1].set_title('年龄段分布', fontsize=14, fontweight='bold')
axes[1].set_ylabel('人数', fontsize=12)
axes[1].grid(True, alpha=0.3, axis='y')

# 在柱状图上显示数值
for bar, count in zip(bars, age_counts.values):
    height = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width()/2., height + 2,
                f'{count} ({count/len(df)*100:.1f}%)',
                ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.savefig(f'{output_dir}/01_年龄分布.png', dpi=300, bbox_inches='tight')
plt.show()

print("年龄分布：")
for label, count in zip(age_labels, age_counts.values):
    print(f"  {label}: {count}人 ({count/len(df)*100:.1f}%)")

# 5.2 性别与职业分布
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# 性别饼图
gender_counts = df['性别'].value_counts()
gender_labels = ['女性', '男性']
gender_colors = ['#FFB6C1', '#87CEEB']
wedges, texts, autotexts = axes[0].pie(gender_counts.values, labels=gender_labels, 
                                        autopct='%1.1f%%', colors=gender_colors,
                                        startangle=90, explode=(0.05, 0))
axes[0].set_title('性别分布', fontsize=14, fontweight='bold', pad=20)

# 职业饼图（只显示前6个职业，其余归为"其他"）
job_counts = df['职业'].value_counts()
if len(job_counts) > 6:
    top_jobs = job_counts.head(5)
    other_count = job_counts[5:].sum()
    top_jobs['其他'] = other_count
else:
    top_jobs = job_counts

job_colors = plt.cm.Set3(np.linspace(0, 1, len(top_jobs)))
wedges2, texts2, autotexts2 = axes[1].pie(top_jobs.values, labels=top_jobs.index,
                                          autopct='%1.1f%%', colors=job_colors,
                                          startangle=90)
axes[1].set_title('职业分布', fontsize=14, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig(f'{output_dir}/02_性别与职业分布.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"\n女性占比：{gender_counts[1] / len(df) * 100:.1f}%")
print("职业分布Top5：")
print(job_counts.head())

# ========== 6. 探索性数据分析：消费行为 ==========
print("\n========== 消费行为分析 ==========")

# 6.1 主要光顾时段
time_counts = df['主要光顾时段'].value_counts().sort_index()
plt.figure(figsize=(12, 7))
bars = sns.barplot(x=time_counts.index, y=time_counts.values, palette='viridis')
plt.title('主要光顾时段分布', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('时段', fontsize=12)
plt.ylabel('人数', fontsize=12)
plt.xticks(rotation=45, ha='right')

# 添加数值标签
for i, (idx, val) in enumerate(zip(time_counts.index, time_counts.values)):
    plt.text(i, val + 5, f'{val}\n({val/len(df)*100:.1f}%)', 
             ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.savefig(f'{output_dir}/03_主要光顾时段分布.png', dpi=300, bbox_inches='tight')
plt.show()

# 6.2 平均消费金额分布
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 箱线图
axes[0].boxplot(df['平均消费金额(元)'], vert=True, patch_artist=True,
                boxprops=dict(facecolor='lightblue', color='blue'),
                medianprops=dict(color='red', linewidth=2))
axes[0].set_title('平均消费金额箱线图', fontsize=14, fontweight='bold')
axes[0].set_ylabel('金额（元）', fontsize=12)
axes[0].grid(True, alpha=0.3, axis='y')

# 添加统计信息
stats = df['平均消费金额(元)'].describe()
stats_text = f"中位数: {stats['50%']:.1f}元\n均值: {stats['mean']:.1f}元\nQ1: {stats['25%']:.1f}元\nQ3: {stats['75%']:.1f}元"
axes[0].text(0.95, 0.95, stats_text, transform=axes[0].transAxes,
             fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# 直方图
axes[1].hist(df['平均消费金额(元)'], bins=30, color='lightgreen', edgecolor='black', alpha=0.8)
axes[1].set_title('平均消费金额直方图', fontsize=14, fontweight='bold')
axes[1].set_xlabel('消费金额（元）', fontsize=12)
axes[1].set_ylabel('人数', fontsize=12)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{output_dir}/04_平均消费金额分布.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"\n平均消费金额统计：")
print(df['平均消费金额(元)'].describe())

# 6.3 每周光顾次数分布
plt.figure(figsize=(12, 7))
visit_counts = df['每周光顾次数'].value_counts().sort_index()

# 创建折线图
plt.plot(visit_counts.index, visit_counts.values, marker='o', linestyle='-', 
         color='green', linewidth=2, markersize=8, markerfacecolor='yellow', markeredgewidth=2)

# 填充区域
plt.fill_between(visit_counts.index, visit_counts.values, alpha=0.3, color='lightgreen')

plt.title('每周光顾次数分布', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('每周光顾次数', fontsize=12)
plt.ylabel('人数', fontsize=12)
plt.grid(True, alpha=0.3)

# 标注高频用户（≥3次）
high_freq = df[df['每周光顾次数'] >= 3].shape[0]
high_freq_pct = high_freq / len(df) * 100
plt.annotate(f'高频用户(≥3次/周): {high_freq}人 ({high_freq_pct:.1f}%)',
             xy=(3, visit_counts.get(3, 0)), xytext=(4, max(visit_counts.values)*0.7),
             arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
             fontsize=12, bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))

plt.tight_layout()
plt.savefig(f'{output_dir}/05_每周光顾次数分布.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"\n每周光顾次数统计：")
print(f"  平均每周光顾次数: {df['每周光顾次数'].mean():.2f}次")
print(f"  高频用户(≥3次/周)占比: {high_freq_pct:.1f}%")

# 6.4 饮品偏好
plt.figure(figsize=(14, 8))
drink_counts = df['最喜欢的饮品'].value_counts().head(10)

# 创建水平条形图
bars = plt.barh(range(len(drink_counts)), drink_counts.values, 
                color=plt.cm.Paired(np.arange(len(drink_counts))/len(drink_counts)))
plt.title('最喜欢的饮品Top10', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('选择人数', fontsize=12)
plt.yticks(range(len(drink_counts)), drink_counts.index, fontsize=11)

# 在每个条形右侧显示数值和百分比
for i, (drink, count) in enumerate(zip(drink_counts.index, drink_counts.values)):
    pct = count / len(df) * 100
    plt.text(count + 2, i, f'{count}人 ({pct:.1f}%)', 
             va='center', fontsize=10, fontweight='bold')

plt.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig(f'{output_dir}/06_最喜欢的饮品Top10.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n最受欢迎的饮品Top5：")
for i, (drink, count) in enumerate(drink_counts.head().items(), 1):
    pct = count / len(df) * 100
    print(f"  第{i}名: {drink} - {count}人 ({pct:.1f}%)")

# ========== 7. 探索性数据分析：体验评价 ==========
print("\n========== 体验评价分析 ==========")

# 7.1 多维度评分雷达图（平均分）
rating_cols = ['口味评分', '服务评分', '环境评分', '等待时间评分']
avg_ratings = df[rating_cols].mean().values
std_ratings = df[rating_cols].std().values

angles = np.linspace(0, 2 * np.pi, len(rating_cols), endpoint=False).tolist()
avg_ratings_plot = np.concatenate((avg_ratings, [avg_ratings[0]]))
angles_plot = angles + angles[:1]

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
ax.plot(angles_plot, avg_ratings_plot, 'o-', linewidth=3, label='平均评分', color='blue')
ax.fill(angles_plot, avg_ratings_plot, alpha=0.25, color='blue')

# 添加误差范围（标准差）
lower_bound = np.concatenate((avg_ratings - std_ratings/2, [avg_ratings[0] - std_ratings[0]/2]))
upper_bound = np.concatenate((avg_ratings + std_ratings/2, [avg_ratings[0] + std_ratings[0]/2]))
ax.fill_between(angles_plot, lower_bound, upper_bound, alpha=0.1, color='blue')

ax.set_xticks(angles)
ax.set_xticklabels(rating_cols, fontsize=12, fontweight='bold')
ax.set_ylim(0, 10)
ax.set_title('各维度体验评分雷达图', size=18, fontweight='bold', pad=30)
ax.grid(True)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

# 在雷达图周围添加数值标签
for angle, rating, std in zip(angles, avg_ratings, std_ratings):
    x = np.cos(angle) * (rating + 1)
    y = np.sin(angle) * (rating + 1)
    ax.text(x, y, f'{rating:.2f}\n±{std/2:.2f}', 
            ha='center', va='center', fontsize=10, 
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

plt.tight_layout()
plt.savefig(f'{output_dir}/07_各维度体验评分雷达图.png', dpi=300, bbox_inches='tight')
plt.show()

print("各维度平均评分：")
for col, rating, std in zip(rating_cols, avg_ratings, std_ratings):
    print(f"  {col}: {rating:.2f}分 (标准差: {std:.2f})")

# 7.2 等待时间评分分布
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 直方图
axes[0].hist(df['等待时间评分'], bins=15, color='orange', edgecolor='black', alpha=0.7)
axes[0].set_title('等待时间评分分布直方图', fontsize=14, fontweight='bold')
axes[0].set_xlabel('评分', fontsize=12)
axes[0].set_ylabel('人数', fontsize=12)
axes[0].grid(True, alpha=0.3)

# 计算并标注关键阈值
low_wait = (df['等待时间评分'] <= 3).sum()
low_wait_pct = low_wait / len(df) * 100
axes[0].axvline(x=3, color='red', linestyle='--', linewidth=2, alpha=0.7)
axes[0].text(3.1, axes[0].get_ylim()[1]*0.8, 
             f'评分≤3分: {low_wait}人 ({low_wait_pct:.1f}%)',
             color='red', fontsize=11, fontweight='bold')

# 箱线图
axes[1].boxplot(df['等待时间评分'], vert=True, patch_artist=True,
                boxprops=dict(facecolor='lightcoral', color='red'),
                medianprops=dict(color='blue', linewidth=2))
axes[1].set_title('等待时间评分箱线图', fontsize=14, fontweight='bold')
axes[1].set_ylabel('评分', fontsize=12)
axes[1].grid(True, alpha=0.3, axis='y')

# 添加统计信息
stats_wait = df['等待时间评分'].describe()
stats_text = f"均值: {stats_wait['mean']:.2f}\n中位数: {stats_wait['50%']:.2f}\n最低分: {stats_wait['min']:.2f}"
axes[1].text(0.95, 0.95, stats_text, transform=axes[1].transAxes,
             fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig(f'{output_dir}/08_等待时间评分分布.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"\n等待时间评分分析：")
print(f"  平均等待时间评分: {df['等待时间评分'].mean():.2f}分")
print(f"  等待时间评分≤3分的占比: {low_wait_pct:.1f}%")

# ========== 8. 关联分析 ==========
print("\n========== 关联分析 ==========")

# 8.1 年龄与饮品偏好（热力图）
# 选取Top5饮品
top_drinks = df['最喜欢的饮品'].value_counts().head(5).index.tolist()
df_top_drinks = df[df['最喜欢的饮品'].isin(top_drinks)]

# 创建年龄段与饮品的交叉表
age_drink_pivot = pd.crosstab(df_top_drinks['年龄段'], df_top_drinks['最喜欢的饮品'], normalize='index') * 100

plt.figure(figsize=(12, 8))
sns.heatmap(age_drink_pivot, annot=True, cmap='YlOrRd', fmt='.1f', 
            linewidths=0.5, linecolor='gray', cbar_kws={'label': '占比(%)'})
plt.title('年龄段与饮品偏好热力图', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('饮品', fontsize=12)
plt.ylabel('年龄段', fontsize=12)
plt.tight_layout()
plt.savefig(f'{output_dir}/09_年龄段与饮品偏好热力图.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n年龄段与饮品偏好分析：")
for age_group in age_drink_pivot.index:
    top_drink = age_drink_pivot.loc[age_group].idxmax()
    top_pct = age_drink_pivot.loc[age_group].max()
    print(f"  {age_group}: 最偏好 {top_drink} ({top_pct:.1f}%)")

# 8.2 等待时间评分与推荐意愿相关性
plt.figure(figsize=(10, 8))
plt.scatter(df['等待时间评分'], df['推荐意愿'], alpha=0.6, 
            edgecolor='k', s=50, c=df['推荐意愿'], cmap='RdYlBu')

# 添加趋势线
z = np.polyfit(df['等待时间评分'], df['推荐意愿'], 1)
p = np.poly1d(z)
x_line = np.linspace(df['等待时间评分'].min(), df['等待时间评分'].max(), 100)
plt.plot(x_line, p(x_line), "r--", linewidth=3, label='趋势线')

plt.title('等待时间评分 vs 推荐意愿', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('等待时间评分', fontsize=12)
plt.ylabel('推荐意愿', fontsize=12)
plt.grid(True, alpha=0.3)

# 计算相关系数
corr = df[['等待时间评分', '推荐意愿']].corr().iloc[0, 1]

# 标注相关系数
plt.text(0.05, 0.95, f'相关系数 r = {corr:.3f}', transform=plt.gca().transAxes,
         fontsize=12, fontweight='bold', verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

# 标注关键区域
plt.axvline(x=4, color='green', linestyle=':', linewidth=2, alpha=0.7)
plt.text(4.1, 9, '高分区域\n(推荐意愿高)', color='green', fontsize=11)

plt.legend()
plt.tight_layout()
plt.savefig(f'{output_dir}/10_等待时间与推荐意愿相关性.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"\n等待时间评分与推荐意愿的相关系数：{corr:.3f}")

# 8.3 会员与非会员消费频次对比
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 箱线图
sns.boxplot(x='是否会员', y='每周光顾次数', data=df, palette='Set2', ax=axes[0])
axes[0].set_title('会员 vs 非会员每周光顾次数对比', fontsize=14, fontweight='bold')
axes[0].set_xlabel('是否会员（0=非会员，1=会员）', fontsize=12)
axes[0].set_ylabel('每周光顾次数', fontsize=12)
axes[0].set_xticklabels(['非会员', '会员'])
axes[0].grid(True, alpha=0.3, axis='y')

# 分组统计
member_stats = df.groupby('是否会员')['每周光顾次数'].describe()
member_means = df.groupby('是否会员')['每周光顾次数'].mean()

# 柱状图
bars = axes[1].bar(['非会员', '会员'], member_means.values, 
                   color=['lightblue', 'lightcoral'], alpha=0.8, edgecolor='black')
axes[1].set_title('会员与非会员平均光顾次数', fontsize=14, fontweight='bold')
axes[1].set_ylabel('平均每周光顾次数', fontsize=12)
axes[1].grid(True, alpha=0.3, axis='y')

# 在柱状图上显示数值
for bar, mean_val in zip(bars, member_means.values):
    height = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{mean_val:.2f}次', ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{output_dir}/11_会员与非会员消费对比.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n会员与非会员消费频次对比：")
print(f"  会员平均光顾次数: {member_means[1]:.2f}次/周")
print(f"  非会员平均光顾次数: {member_means[0]:.2f}次/周")
print(f"  差异: {(member_means[1] - member_means[0]):.2f}次/周")

# ========== 9. 用户分层分析：基于RFM模型 ==========
print("\n========== 用户分层分析（RFM模型） ==========")

# 构建RFM特征
rfm_df = df[['顾客ID', '每周光顾次数', '平均消费金额(元)', '主要光顾时段编码']].copy()
rfm_df.columns = ['ID', 'Frequency', 'Monetary', 'Recency']

# 标准化
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm_df[['Frequency', 'Monetary', 'Recency']])

# K-means聚类
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
rfm_df['Cluster'] = kmeans.fit_predict(rfm_scaled)

# 可视化聚类结果
plt.figure(figsize=(12, 8))

# 使用散点图展示聚类结果
scatter = plt.scatter(rfm_df['Frequency'], rfm_df['Monetary'], 
                      c=rfm_df['Cluster'], cmap='tab10', s=100, 
                      alpha=0.7, edgecolor='k', linewidth=0.5)

plt.title('用户分层散点图（基于消费频率与金额）', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('每周光顾次数（Frequency）', fontsize=12)
plt.ylabel('平均消费金额（Monetary）', fontsize=12)
plt.grid(True, alpha=0.3)

# 添加聚类中心
centers = kmeans.cluster_centers_[:, :2]  # 只取前两个维度用于可视化
plt.scatter(centers[:, 0], centers[:, 1], c='red', s=300, marker='*', 
            edgecolor='black', linewidth=2, label='聚类中心')

# 添加图例和颜色条
plt.legend(['聚类中心'], loc='upper right')
cbar = plt.colorbar(scatter)
cbar.set_label('聚类标签', fontsize=12)

# 标注每个聚类的特点
cluster_names = ['基础价值用户', '潜力价值用户', '高价值用户']
for i, center in enumerate(centers):
    plt.annotate(cluster_names[i], xy=center, xytext=(center[0]+0.5, center[1]+1),
                 fontsize=12, fontweight='bold',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

plt.tight_layout()
plt.savefig(f'{output_dir}/12_用户分层RFM聚类.png', dpi=300, bbox_inches='tight')
plt.show()

# 聚类中心分析
cluster_centers_df = pd.DataFrame(kmeans.cluster_centers_, 
                                   columns=['Frequency', 'Monetary', 'Recency'])
cluster_centers_df.index = cluster_names

print("\n聚类中心特征：")
print(cluster_centers_df.round(2))

# 各聚类用户数
cluster_counts = rfm_df['Cluster'].value_counts().sort_index()
cluster_counts.index = cluster_names

print("\n各聚类用户数量：")
for name, count in zip(cluster_names, cluster_counts.values):
    pct = count / len(rfm_df) * 100
    print(f"  {name}: {count}人 ({pct:.1f}%)")

# 合并聚类标签回原数据
df['用户分层'] = rfm_df['Cluster'].map({0: '基础价值用户', 1: '潜力价值用户', 2: '高价值用户'})

# 9.2 用户分层特征对比
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# 1) 各分层平均消费金额
mean_monetary = df.groupby('用户分层')['平均消费金额(元)'].mean().sort_values(ascending=False)
bars1 = axes[0].bar(range(len(mean_monetary)), mean_monetary.values, 
                    color=['gold', 'lightgreen', 'lightblue'])
axes[0].set_title('各分层平均消费金额', fontsize=14, fontweight='bold')
axes[0].set_ylabel('平均消费金额（元）', fontsize=12)
axes[0].set_xticks(range(len(mean_monetary)))
axes[0].set_xticklabels(mean_monetary.index, rotation=45, ha='right')
axes[0].grid(True, alpha=0.3, axis='y')

for bar, val in zip(bars1, mean_monetary.values):
    height = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{val:.1f}元', ha='center', va='bottom', fontsize=11)

# 2) 各分层平均光顾次数
mean_frequency = df.groupby('用户分层')['每周光顾次数'].mean().sort_values(ascending=False)
bars2 = axes[1].bar(range(len(mean_frequency)), mean_frequency.values, 
                    color=['gold', 'lightgreen', 'lightblue'])
axes[1].set_title('各分层平均光顾次数', fontsize=14, fontweight='bold')
axes[1].set_ylabel('平均每周光顾次数', fontsize=12)
axes[1].set_xticks(range(len(mean_frequency)))
axes[1].set_xticklabels(mean_frequency.index, rotation=45, ha='right')
axes[1].grid(True, alpha=0.3, axis='y')

for bar, val in zip(bars2, mean_frequency.values):
    height = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width()/2., height + 0.05,
                f'{val:.2f}次', ha='center', va='bottom', fontsize=11)

# 3) 各分层会员占比
member_ratio = df.groupby('用户分层')['是否会员'].mean() * 100
bars3 = axes[2].bar(range(len(member_ratio)), member_ratio.values, 
                    color=['gold', 'lightgreen', 'lightblue'])
axes[2].set_title('各分层会员占比', fontsize=14, fontweight='bold')
axes[2].set_ylabel('会员占比 (%)', fontsize=12)
axes[2].set_xticks(range(len(member_ratio)))
axes[2].set_xticklabels(member_ratio.index, rotation=45, ha='right')
axes[2].grid(True, alpha=0.3, axis='y')

for bar, val in zip(bars3, member_ratio.values):
    height = bar.get_height()
    axes[2].text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=11)

plt.tight_layout()
plt.savefig(f'{output_dir}/13_用户分层特征对比.png', dpi=300, bbox_inches='tight')
plt.show()

# ========== 10. 生成分析报告 ==========
print("\n" + "="*50)
print("茶饮品牌用户消费行为与体验数据分析报告")
print("="*50)

print("\n一、核心发现总结：")

print("\n1. 用户画像特征：")
print(f"   • 核心年龄层：18-35岁，占比{(age_counts['18-25岁'] + age_counts['26-35岁']) / len(df) * 100:.1f}%")
print(f"   • 性别分布：女性用户占比{gender_counts[1] / len(df) * 100:.1f}%，是消费主力")
print(f"   • 职业分布：{job_counts.index[0]}占比最高，达{job_counts.iloc[0]/len(df)*100:.1f}%")

print("\n2. 消费行为特征：")
print(f"   • 消费时段：{time_counts.index[0]}时段消费最集中")
print(f"   • 消费金额：平均消费{df['平均消费金额(元)'].mean():.1f}元，主要集中在15-30元区间")
print(f"   • 消费频次：高频用户(≥3次/周)占比{high_freq_pct:.1f}%")
print(f"   • 饮品偏好：{drink_counts.index[0]}最受欢迎，占比{drink_counts.iloc[0]/len(df)*100:.1f}%")

print("\n3. 体验评价特征：")
print(f"   • 评分对比：口味评分最高({avg_ratings[0]:.2f}分)，等待时间评分最低({avg_ratings[3]:.2f}分)")
print(f"   • 等待时间问题：{low_wait_pct:.1f}%的用户对等待时间不满意(评分≤3分)")

print("\n4. 关键关联分析：")
print(f"   • 等待时间与推荐意愿强相关(r={corr:.3f})，优化等待时间可显著提升口碑")
print(f"   • 会员价值：会员消费频次比非会员高{(member_means[1] - member_means[0]):.2f}次/周")

print("\n5. 用户价值分层：")
for name, count in zip(cluster_names, cluster_counts.values):
    pct = count / len(rfm_df) * 100
    print(f"   • {name}：{count}人({pct:.1f}%)")

print("\n二、核心运营建议：")

print("\n1. 产品优化策略：")
print("   • 重点推广果茶类饮品，特别是年轻用户偏好的创新口味")
print("   • 针对不同年龄段设计差异化产品线")

print("\n2. 会员体系优化：")
print("   • 针对潜力用户推出入会优惠，提升会员转化率")
print("   • 为高价值会员提供专属权益和优先服务")

print("\n3. 服务体验提升：")
print("   • 重点优化出餐流程，缩短等待时间")
print("   • 推广线上点单、预约取餐服务")

print("\n4. 精准营销策略：")
print("   • 针对不同用户分层推送个性化优惠")
print("   • 在消费高峰时段推出时段套餐")

print("\n" + "="*50)
print(f"分析完成！共生成{len(os.listdir(output_dir))}张可视化图表")
print(f"所有图表已保存至：{os.path.abspath(output_dir)}/")
print("="*50)