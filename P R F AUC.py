def calculate_confusion_matrix(y_true, y_pred):
    # 初始化四个计数器
    tp = fp = tn = fn = 0
    # 遍历每个样本的真实标签和预测标签
    for true, pred in zip(y_true, y_pred):
        if true == 1 and pred == 1:
            tp += 1  # 真正例：实际为正，预测为正
        elif true == 0 and pred == 1:
            fp += 1  # 假正例：实际为负，预测为正
        elif true == 0 and pred == 0:
            tn += 1  # 真负例：实际为负，预测为负
        elif true == 1 and pred == 0:
            fn += 1  # 假负例：实际为正，预测为负
    return tp, fp, tn, fn
def calculate_p_value(y_true, y_pred):
    # 首先计算混淆矩阵
    tp, fp, tn, fn = calculate_confusion_matrix(y_true, y_pred)
    # 避免除零错误
    if tp + fp == 0:
        return 0
    # 计算精确率：正确预测的正样本占所有预测为正样本的比例
    return tp / (tp + fp)
def calculate_r_value(y_true, y_pred):
    # 首先计算混淆矩阵
    tp, fp, tn, fn = calculate_confusion_matrix(y_true, y_pred)
    # 避免除零错误
    if tp + fn == 0:
        return 0
    # 计算召回率：正确预测的正样本占所有真实正样本的比例
    return tp / (tp + fn)
def calculate_f_value(y_true, y_pred, beta=1):
    # 计算精确率和召回率
    p = calculate_p_value(y_true, y_pred)
    r = calculate_r_value(y_true, y_pred)
    # 如果精确率和召回率都为0，避免除零错误
    if p + r == 0:
        return 0
    # 计算β的平方
    beta_sq = beta * beta
    # 计算F值：精确率和召回率的加权调和平均
    return (1 + beta_sq) * p * r / (beta_sq * p + r)
def calculate_auc(y_true, y_scores):
    # 将正样本和负样本的得分分开存储
    pos_scores = [score for score, label in zip(y_scores, y_true) if label == 1]
    neg_scores = [score for score, label in zip(y_scores, y_true) if label == 0]
    # 初始化计数器和总对数
    count = 0
    total_pairs = len(pos_scores) * len(neg_scores)
    # 遍历所有正负样本对
    for pos_score in pos_scores:
        for neg_score in neg_scores:
            if pos_score > neg_score:
                count += 1  # 正样本得分高于负样本，完全正确
            elif pos_score == neg_score:
                count += 0.5  # 得分相等，各算一半正确
    # 如果没有正负样本对，返回0.5（随机猜测的水平）
    if total_pairs == 0:
        return 0.5
    # 计算AUC：正确比较的对数占总对数的比例
    return count / total_pairs
def calculate_metrics(y_true, y_pred, y_scores=None):
    # 计算混淆矩阵
    tp, fp, tn, fn = calculate_confusion_matrix(y_true, y_pred)
    # 计算精确率、召回率和F1值
    p = calculate_p_value(y_true, y_pred)
    r = calculate_r_value(y_true, y_pred)
    f1 = calculate_f_value(y_true, y_pred)
    # 构建结果字典
    results = {
        'confusion_matrix': {
            'TP': tp,  # 真正例
            'FP': fp,  # 假正例
            'TN': tn,  # 真负例
            'FN': fn  # 假负例
        },
        'precision': p,  # 精确率
        'recall': r,  # 召回率
        'f1_score': f1  # F1值
    }
    # 如果提供了预测得分，计算AUC
    if y_scores is not None:
        auc = calculate_auc(y_true, y_scores)
        results['auc'] = auc  # AUC值
    return results
# 测试示例
if __name__ == "__main__":
    # 测试数据
    y_true = [1, 0, 1, 1, 0, 1, 0, 0, 1, 0]  # 真实标签
    y_pred = [1, 0, 0, 1, 0, 1, 1, 0, 1, 0]  # 预测标签
    y_scores = [0.9, 0.2, 0.4, 0.8, 0.3, 0.7, 0.6, 0.1, 0.85, 0.25]  # 预测得分
    # 计算各项指标
    metrics = calculate_metrics(y_true, y_pred, y_scores)
    # 打印结果
    print("混淆矩阵:")
    print(f"TP: {metrics['confusion_matrix']['TP']}, FP: {metrics['confusion_matrix']['FP']}")
    print(f"TN: {metrics['confusion_matrix']['TN']}, FN: {metrics['confusion_matrix']['FN']}")
    print(f"\n精确率(P值): {metrics['precision']:.4f}")
    print(f"召回率(R值): {metrics['recall']:.4f}")
    print(f"F1值: {metrics['f1_score']:.4f}")
    print(f"AUC值: {metrics['auc']:.4f}")
    # 额外演示：计算不同beta值的F值
    print(f"\n不同beta值的F值:")
    for beta in [0.5, 1, 2]:
        f_value = calculate_f_value(y_true, y_pred, beta)
        print(f"F{beta}值: {f_value:.4f}")