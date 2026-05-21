import mynn as nn
import numpy as np
from struct import unpack
import gzip
import matplotlib.pyplot as plt

# 加载模型（改为你的最佳模型路径）
model = nn.models.Model_MLP()
model.load_model(r'.\best_models\mlp_best_model.pickle')

# 加载测试集
test_images_path = r'.\dataset\MNIST\t10k-images-idx3-ubyte.gz'
test_labels_path = r'.\dataset\MNIST\t10k-labels-idx1-ubyte.gz'

with gzip.open(test_images_path, 'rb') as f:
    magic, num, rows, cols = unpack('>4I', f.read(16))
    test_imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 28*28) / 255.0
with gzip.open(test_labels_path, 'rb') as f:
    magic, num = unpack('>2I', f.read(8))
    test_labs = np.frombuffer(f.read(), dtype=np.uint8)

# 预测
logits = model(test_imgs)
preds = np.argmax(logits, axis=1)

# 手动计算混淆矩阵
num_classes = 10
cm = np.zeros((num_classes, num_classes), dtype=int)
for t, p in zip(test_labs, preds):
    cm[t, p] += 1

# 绘制混淆矩阵
plt.figure(figsize=(8,6))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Confusion Matrix - MLP (93.78% accuracy)')
plt.colorbar()
tick_marks = np.arange(num_classes)
plt.xticks(tick_marks, range(num_classes))
plt.yticks(tick_marks, range(num_classes))
plt.xlabel('Predicted Label')
plt.ylabel('True Label')

# 在每个格子中显示数字
thresh = cm.max() / 2.
for i in range(num_classes):
    for j in range(num_classes):
        plt.text(j, i, format(cm[i, j], 'd'),
                 ha="center", va="center",
                 color="white" if cm[i, j] > thresh else "black")
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300)
plt.show()

# 找出错误样本
errors = np.where(preds != test_labs)[0]
print(f"Total errors: {len(errors)} / {len(test_labs)}")

# 显示前 16 个错误样本
fig, axes = plt.subplots(4, 4, figsize=(8,8))
for i, idx in enumerate(errors[:16]):
    ax = axes[i//4, i%4]
    ax.imshow(test_imgs[idx].reshape(28,28), cmap='gray')
    ax.set_title(f"True:{test_labs[idx]}, Pred:{preds[idx]}")
    ax.axis('off')
plt.tight_layout()
plt.savefig('error_samples.png', dpi=300)
plt.show()