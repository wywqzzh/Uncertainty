现在你的任务是阅读：docs/task.md docs/procedural_design.md docs/model.md三个文档理解当前项目的主要目标、模型的数学定义和设计逻辑。然后阅读整个代码库中的所有文件，理解当前模型具体的实现细节和数据处理流程。






现在我需要你帮我写simulation：
（1）输入真实数据，同样可以选择多个数据集，以这些数据集中的trial为每个trial的实验设定
（2）设置多种不同的类型的模型（基于update model、norm）
（3）为每个模型设置具体参数，这些参数设置要求可以手动设置。可以在脚本中写函数来为不同的模型设置参数，然后用户可以直接在函数中修改这些参数
（4）基于设置的参数和trial数据进行模拟生成预测序列和选择序列（暂时不考虑stopping，通过参数为每个数据集指定exploration的长度比如"4,5,10",每个trial exploration长度相同）
（5）保存数据结果到data/simulation中
（6）scripts中写一个类似scripts/2.3fit_model_grid.py脚本，同样给定数据集、update model、norm等，读取这些数据集并行进行拟合，保存到outputs/simulation_fit
（7）写一个类似scripts/3.5.plot_combined_diagnostics.py的脚本对这些模拟数据进行分析并保存到scripts/simulation_figs



帮我检查scripts/1.simulate_model_grid.py、scripts/2.fit_simulation_grid.py、


现在你的任务是：
（1）对当前脚本部分进行重构，在保证功能的前提下简化代码越简单越好，删除没用的部分，并加上详细的处理
（2）检查tests中的测试，有些删除的脚本的测试可以删除，某些改名的脚本的测试需要修改调用方式


现在修改scripts/2.fit_simulation_grid.py和scripts/3.6plot_simulation_combined_diagnostics.py，使得对于每个simulation的数据使用其对应的生成模型的设置来进行fit和plot，而


不需要同时设置simulation-update-modes、simulation-normalizations和update-mode、normalization
但是还是需要设置update-mode、normalization或者simulation-update-modes、simulation-normalizations来选择使用哪个数据的，现在你全部删除了怎么回事儿

来说明不同的模型设置的区别，比如sfp-10和普通、update model、norm方式