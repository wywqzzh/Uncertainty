现在你的任务是阅读：docs/task.md docs/procedural_design.md docs/model.md三个文档理解当前项目的主要目标、模型的数学定义和设计逻辑。然后阅读整个代码库中的所有文件，理解当前模型具体的实现细节和数据处理流程。







现在帮我写一个脚本来执行fit，对于每个输入的数据，遍历所有可能的update_mode、normalization进行并行的fit，比如输入是3个数据Yaya_mask、eyeMovement_Yaya_20sessions、Xixi，那么执行3*3*3种并行，相当于并行执行27个scripts/2.0fit_subject_stages.py，其中内部的n-jobs设置为1不再并行计算。


现在将所有UPDATE_MODES、NORMALIZATIONS都改成直接写在参数种的字符，不需要再进入变量UPDATE_MODES、NORMALIZATIONS这样的中间变量

现在将scripts/3.2.plot_obs_sigma.py这个进行修改，如果是"init_sigma", "separate"则话两张子图，init和explore,如果是single则只画一个。此外docs/prompt.md
scripts/3.1.plot_model_summary.py
scripts/3.2.plot_obs_sigma.py
scripts/3.3.plot_belief_over_time.py三个脚本都按照fit类似的方式组织文件夹存放图

绘图脚本默认输出到scripts/figs/<model_spec_suffix>/，目录组织方式与fit输出的
outputs/subject_fit/<model_spec_suffix>/保持一致。


现在修改这些画图代码的参数输入方式，可以选择数据、UPDATE_MODES、NORMALIZATIONS、bias等，同样可以选择多个值，类似于scripts/2.3fit_model_grid.py

绘图脚本支持类似fit grid的批量参数：--file-prefix/--file-prefixes、--update-mode/--update-modes、--normalization/--normalizations均使用逗号分隔；--biases中单个bias组合仍使用逗号，因此多个bias组合使用分号分隔，例如side,switch,class;side;none。

新增综合诊断图脚本scripts/3.5.plot_combined_diagnostics.py，将model summary、obs sigma、belief over time整合到一张大图中；参数输入和输出目录规则与当前绘图脚本/fit grid保持一致。


现在帮我将三个脚本画的图放在一起，画一张更大的综合的图，你可以自己觉得图形排列的方式但是务必保证排列清晰。还是按照当前画图代码和训练种的参数输入方式和输出目录


