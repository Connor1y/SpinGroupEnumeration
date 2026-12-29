# 用 Python 分发并扩展六类共度自旋群

本包的做法是把普通母群、枚举方法、编号和坐标约定放在一起。用户安装后，在自己的机器上计算所需的群操作、Wyckoff 位置、布里渊区和电子表示。运行时无需连接网站、集群或材料识别服务。

[121 条约定和适用边界](conventions.zh.md) · [原始枚举](method.md) · [大指数算法](extension.md) · [验证记录](validation.md)

## 1. 安装

推荐 Python 3.12。已有私有仓库读取权限且 Git 已配置凭据时，可以直接安装指定版本。

~~~sh
python -m pip install "git+https://github.com/Connor1y/SpinGroupEnumeration.git@v0.2.0rc1"
~~~

也可以在 [GitHub Release](https://github.com/Connor1y/SpinGroupEnumeration/releases/tag/v0.2.0rc1) 下载 wheel 后，在下载目录执行下面的命令。

~~~sh
python -m pip install spingroup_enumeration-0.2.0rc1-py3-none-any.whl
~~~

这两个命令选一个即可。本地已有源码时也可以用 `python -m pip install .`。pip 会安装四个 Python 依赖。完全断网的电脑需要事先备好适合目标操作系统及 Python 版本的依赖 wheel。库内核验需要 Python 断言，请保持正常模式。

## 2. 只枚举选中的群

~~~python
from spinenum import enumerate_groups

# 只生成 60 号母群中 i_k = 8 的 216 个群
for g in enumerate_groups("SSG", parent=60, ik=8):
    print(g.identifier, g.it, g.spin_dimension, g.symbol)

# 只取 13、16 两个指数
groups = enumerate_groups("SLG", parent=7, ik=[13, 16], wp=True)

# 从 1 到 16，都包含在内。遍历迭代器时才会计算。
for g in enumerate_groups("SRG", parent=2, max_ik=16, bz=True):
    print(g.local_id, g.k_labels)
~~~

省略 `parent` 即覆盖该族全部母群。`ik` 和 `max_ik` 必须二选一。某个合法组合可能没有任何群。例如三维 230 号母群在指数 13 下无符合条件的作用。

| 名称 | 实空间维数、周期数 (D,p) | 母群范围 | 周期方向 |
|---|---|---|---|
| SSG 空间 | (3,3) | 1–230 | x,y,z |
| SLG 层 | (3,2) | 1–80 | x,y |
| SPLG 平面 | (2,2) | 1–17 | x,y，网站数组中补齐固定法向 |
| SRG 杆 | (3,1) | 1–75 | z |
| SFG 饰带 | (2,1) | 1–7 | x |
| SCG 链 | (1,1) | 1–2 | x |

所有家族的自旋空间都保留三分量。`spin_dimension` 表示有序磁矩张成空间 W 的维数。

## 3. 按网站主号查询

~~~python
from spinenum import get_group

g = get_group("SSG", "60.1.8.73", wp=True, bz=True,
              rep="both", kpoints=["Γ", "Z"])
print(g.record_id)                    # B060-08-00038
print(g.wp["Multiplicity"])           # [64, 32, 32, 32]
print(len(g.k_labels), len(g.bz["path"]))  # 27 26
print(g.generator_indices)            # (40, 56, 24, 4, 3, 1)
print(g.generators[0])
~~~

`60.1.8.73` 在 60 号母群、指数 8 的枚举结果中是第 38 个代表。末位 73 属于目录编号。`.L`、`.P`、`.P1` 等后缀都是编号的一部分。遇到历史歧义，须给出来源。

~~~python
a = get_group("SSG", "2.1.6.4", namespace="catalog")
b = get_group("SSG", "2.1.6.4", namespace="identify-0.17.1")
assert (a.identifier, b.identifier) == ("2.1.6.3", "2.1.6.5")
~~~

### 读取操作和坐标

- `g.H` 的列给出母群原胞坐标中的磁平移格。`g.setting` 与 `g.origin` 把这组 H 坐标送到输出坐标。`g.spin_basis` 作用于自旋。
- `g.operations.R, t, U, anti` 依次给出实空间旋转、平移、自旋作用和反幺正标志。实空间按列向量使用 `R[i] @ x + t[i]`，自旋使用 `U[i] @ m`。`operations.spinor` 提供一致的电子自旋提升。
- `operations.section_size` 是纯自旋副本展开前的空间陪集数。共线、共面、非共面分别使用 4、2、1 倍电子计算截面。共线群保留连续的纯自旋对称。
- `operations.products(i,j)` 支持数组广播。`operations.product` 会展开整个乘法表。`g.kernel` 给出在 W 上作用为恒等的空间陪集索引。
- `g.wp["sites"][i]` 包含代表点 `Q`、轨道 `orbit`、稳定子 `stabilizer`、磁矩投影 `projector`、基 `basis` 及输运结果 `moments`。`Q` 和 `orbit` 作用于 `[x,y,z,1]`，`basis` 作用于 `[mx,my,mz]`。
- `g.bz["affine24"][i]` 作用于 `[1,u,v,w]`，结果除以 24。三维 `path` 中的端点在 `path_coords` 可查。低维库原来只有参数化点、线时不添加路径。参考度量仅表示与对称性相容的例子。

## 4. 计算和理解表示表

~~~python
r = g.rep["Γ"]["single"]
print(r.characters.shape)              # (11, 32)
print(r.representations[0].D.shape)    # (64, 1, 1)
print(r.character_expression(5, 1))    # sqrt(2)
print(r.unitary[0].names)
print(r.check(all_pairs=True))

# 指定一条参数线上的一般位置，或者直接指定磁倒格坐标
a = g.representation("A", "double", uvw=(0.19, 0, 0))
b = g.representation([0.19, 0, 0.5], "double")
~~~

`rep="single"`、`"double"`、`"both"` 可以分别选单值、双值和两者。`rep=True` 同 `"both"`。不传 `kpoints` 会计算全部命名位置，包括参数化位置的默认采样。求单个位置也可先只取群，再调用 `g.representation`。参数改变小群时，请换成相应的特殊标签或使用显式向量。

`operation_indices` 从零起，将表中的操作对应到 `g.operations`。`r.h` 是幺正子群阶，前 h 个操作为幺正。特征标只对这部分给出。`r.unitary` 是幺正子群表。`r.representations` 是完整表，其中 `type` 为 U、a、b、c，`parts` 和 `multiplicity` 记录限制到幺正子群时的成分与重数。反幺正矩阵还须右接复共轭 K。

`r.character_expression(row,operation)` 的 row 是从 1 开始的本地行号，operation 是从 0 开始的表内操作号。若需要幺正子群单独的行，加 `unitary=True`。允许表示基和行序与网站不同。比较时使用全部幺正操作的特征标、维数和类型。只有单值 Γ 点可下降到普通空间点群的成分才给三套普通名称。

## 5. 扩展到更大指数

~~~python
e = next(enumerate_groups("SSG", parent=60, ik=13, wp=True, bz=True))
print(e.local_id)              # ext1/SSG/60/13/1
print(e.identifier)            # None
print(e.extension)             # 整数相位数据
print(e.bz["matched"])         # True
print(e.representation("Z", "double").dimensions)
~~~

网站已编目的指数为 1–12。更大指数仍可求实空间群作用和自旋作用、WP、参考 BZ，以及指定 k 的表示。扩展项有本地 ID，可用 `get_group("SSG", e.local_id)` 复算。未登记的 L₀ 号、国际符号、显示生成元槽位、跨库对应和材料识别号留空。实际核由 `H` 与 `kernel` 确定。

`matched=True` 表示有整格变换把全部有符号点操作送入已知模板，坐标已变换回当前磁原胞。匹配不到时保留 Γ 和显式 k 查询。电子表计算要构造稠密小群矩阵。指数很大时建议只算需要的点，或逐表调用 `g.iter_representations()`。更多边界见 [121 条约定](conventions.zh.md)。

## 6. 断点续跑和本地查表

~~~python
from spinenum import build_database, Database

report = build_database("example.sqlite", "SRG", parent=2, max_ik=16,
                        wp=True, bz=True, rep="both",
                        kpoints=["Γ", "Z"], progress=print)
with Database("example.sqlite") as db:
    item = next(db.search("SRG", parent=2, ik=13))
    group = db.get_group("SRG", item["local_id"])
    table = db.representation("SRG", item["local_id"], "Z", "double")
    print(group.local_id, table.dimensions)
~~~

可以先生成操作，再对同一文件补 WP、BZ 或表示表。中断后重复原命令。已经提交的群和表会复用。`db.representation` 仅读取已保存的表。文件只缓存标准采样点，其他参数由群对象现场计算。一个文件可以保存多个家族。不同版本的缓存不能直接混写。

同一流程可从终端运行。

~~~sh
spinenum build example.sqlite --family SRG --parent 2 --max-ik 16 --wp --bz --rep both --kpoints Gamma Z
~~~

## 7. 六库对应

~~~python
from spinenum import correspondence

p = get_group("SPLG", "5.1.2.1.P1")
for link in p.correspondences():
    if link["family"] == "SLG":
        print(link["identifier"])        # 13.1.2.7.P1
        witness = correspondence(link["paths"][0]["id"])
        print(witness["magnetic_basis_map"], witness["spin_basis_map"])
~~~

坐标变换和置换始终按记录的 source 到 target 解释。反向浏览时检查 `forward`。跨家族存在群对应并不直接确定电子表示的对应。

## 8. 从源码复核

~~~sh
python -m unittest discover -s tests -v
python -m spinenum --family SSG --parent 60 --ik 8 --check --matrices --representatives
python -m spinenum.pbcn
python -m tools.check_extension --ik 13 14 15 16
~~~

完整商群的特征标算法与大指数平面算法可以独立运行。`tools.check_extension` 在共同范围逐群比较。web 编号、轴顺序和原始约定来源见 [核验说明](validation.md)。
