"""Обучение модели и сбор псевдо-меток."""

import time
import torch
import torch.nn.functional as F
from tqdm import tqdm


def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs, device):
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_acc = 0.0
    best_model_weights = None
    start_time = time.time()
    
    for epoch in range(num_epochs):
        epoch_start = time.time()
        print(f"\nЭПОХА {epoch+1}/{num_epochs} — начало")
        
        # ТРЕНИРОВКА
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
        train_loss = running_loss / len(train_loader)
        train_acc = 100.0 * correct / total
        
        # ВАЛИДАЦИЯ
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
                
        val_loss = val_loss / len(val_loader)
        val_acc = 100.0 * val_correct / val_total
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_weights = model.state_dict().copy()
        
        epoch_time = time.time() - epoch_start
        total_time = time.time() - start_time
        eta_seconds = (total_time / (epoch+1)) * (num_epochs - epoch - 1)
        
        print(f"Эпоха [{epoch+1}/{num_epochs}] завершена за {epoch_time/60:.1f} мин | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}%")
        print(f"Осталось примерно: {eta_seconds/60:.1f} мин")
        
    model.load_state_dict(best_model_weights)
    total_time_min = (time.time() - start_time) / 60
    print(f"\nОБУЧЕНИЕ ЗАВЕРШЕНО за {total_time_min:.1f} мин")
    print(f"Лучшая Val Accuracy: {best_val_acc:.2f}%")
    
    return model, history


def collect_pseudo_labels(model, unlabeled_loader, confidence_threshold, device):
    model.eval()
    confident_paths = []
    confident_labels = []
    start_time = time.time()

    pbar = tqdm(unlabeled_loader, desc="Прогон неразмеченных данных", unit="батч")

    with torch.no_grad():
        for images, paths in pbar:
            images = images.to(device)
            outputs = model(images)
            probs = F.softmax(outputs, dim=1)
            max_probs, pred_labels = probs.max(dim=1)
            mask = max_probs > confidence_threshold
            
            for idx in range(len(paths)):
                if mask[idx]:
                    confident_paths.append(paths[idx])
                    confident_labels.append(pred_labels[idx].item())
            
            pbar.set_postfix({"Уверенных": len(confident_paths)})

    elapsed = time.time() - start_time
    print(f"\nПрогон завершен за {elapsed/60:.1f} мин.")
    print(f"Уверенных предсказаний (> {confidence_threshold}): {len(confident_paths)}")
    return confident_paths, confident_labels