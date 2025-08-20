from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pickle
from tensorflow.keras.models import load_model
import xgboost as xgb
import json
from datetime import datetime, timedelta

app = Flask(__name__)
CORS(app)  # 允許前端跨域請求

# 全域變數儲存模型
models = {}
prediction_cache = {}

# 載入所有模型
def load_models():
    try:
        # 載入XGBoost模型
        models['xgb'] = xgb.Booster()
        models['xgb'].load_model('models/xgboost_model.json')
        
        # 載入隨機森林模型
        with open('models/random_forest.pkl', 'rb') as f:
            models['rf'] = pickle.load(f)
            
        # 載入LSTM模型
        models['lstm'] = load_model('models/lstm_model.h5')
        
        # 載入CNN模型
        models['cnn'] = load_model('models/cnn_model.h5')
        
        print("所有模型載入完成")
    except Exception as e:
        print(f"模型載入錯誤: {str(e)}")

# 序列轉換函數
def sequence_to_lstm_input(history, time_steps=10):
    """將歷史數據轉換為LSTM輸入格式"""
    seq = []
    for result in history[-time_steps:]:
        if result == 'B': 
            seq.append([1.0, 0.0, 0.0])  # B: [1,0,0]
        elif result == 'P': 
            seq.append([0.0, 1.0, 0.0])  # P: [0,1,0]
        else: 
            seq.append([0.0, 0.0, 1.0])  # T: [0,0,1]
    
    # 填充不足的時間步長
    while len(seq) < time_steps:
        seq.insert(0, [0.0, 0.0, 0.0])  # 用零向量填充
    
    return np.array(seq)

def sequence_to_cnn_input(history, length=20):
    """將歷史數據轉換為CNN輸入格式"""
    seq = []
    for result in history[-length:]:
        if result == 'B': 
            seq.append([1.0])  # B: 1
        elif result == 'P': 
            seq.append([0.0])  # P: 0
        else: 
            seq.append([0.5])  # T: 0.5
    
    # 填充不足的長度
    while len(seq) < length:
        seq.insert(0, [0.0])  # 用0填充
    
    return np.array(seq)

# 特徵提取函數
def extract_features(history):
    """提取進階特徵"""
    if len(history) == 0:
        return [0.33, 0.33, 0.34, 0, 0, 0, 0, 0, 0]
    
    recent = history[-20:] if len(history) >= 20 else history
    
    # 基礎統計
    b_count = recent.count('B')
    p_count = recent.count('P')
    t_count = recent.count('T')
    total = len(recent)
    
    # 概率特徵
    prob_b = b_count / total if total > 0 else 0.33
    prob_p = p_count / total if total > 0 else 0.33
    prob_t = t_count / total if total > 0 else 0.34
    
    # 趨勢特徵
    last_5 = history[-5:] if len(history) >= 5 else history
    trend_b = last_5.count('B') / len(last_5) if last_5 else 0
    trend_p = last_5.count('P') / len(last_5) if last_5 else 0
    trend_t = last_5.count('T') / len(last_5) if last_5 else 0
    
    # 波動特徵
    changes = 0
    for i in range(1, min(10, len(history))):
        if history[-i] != history[-(i+1)]:
            changes += 1
    volatility = changes / min(9, len(history)-1) if len(history) > 1 else 0
    
    features = [
        prob_b, prob_p, prob_t,           # 基礎概率
        trend_b, trend_p, trend_t,         # 近期趨勢
        volatility,                        # 波動率
        len(history) / 100.0              # 歷史長度標準化
    ]
    
    return features

# 預測結果處理函數
def process_xgb_prediction(prediction):
    """處理XGBoost預測結果"""
    # XGBoost可能輸出單個值或數組
    if isinstance(prediction, np.ndarray):
        if prediction.size == 3:
            probs = prediction[0] if prediction.ndim > 1 else prediction
        else:
            # 多類別輸出需要softmax
            probs = np.exp(prediction) / np.sum(np.exp(prediction))
    else:
        # 單一數值輸出
        prob_b = float(prediction)
        prob_p = 1.0 - prob_b
        prob_t = 0.0
        return {'probB': prob_b, 'probP': prob_p, 'probT': prob_t}
    
    # 確保概率總和為1
    prob_b = float(probs[0]) if len(probs) > 0 else 0.33
    prob_p = float(probs[1]) if len(probs) > 1 else 0.33
    prob_t = float(probs[2]) if len(probs) > 2 else 0.34
    
    total = prob_b + prob_p + prob_t
    if total > 0:
        prob_b /= total
        prob_p /= total
        prob_t /= total
    
    return {'probB': prob_b, 'probP': prob_p, 'probT': prob_t}

def process_rf_prediction(prediction):
    """處理隨機森林預測結果"""
    # 隨機森林輸出概率數組
    if hasattr(prediction, 'shape') and prediction.shape[0] == 1:
        probs = prediction[0]
    else:
        probs = prediction
    
    prob_b = float(probs[0]) if len(probs) > 0 else 0.33
    prob_p = float(probs[1]) if len(probs) > 1 else 0.33
    prob_t = float(probs[2]) if len(probs) > 2 else 0.34
    
    return {'probB': prob_b, 'probP': prob_p, 'probT': prob_t}

def process_lstm_prediction(prediction):
    """處理LSTM預測結果"""
    # LSTM輸出3個類別的概率
    probs = prediction[0] if prediction.ndim > 1 else prediction
    
    prob_b = float(probs[0]) if len(probs) > 0 else 0.33
    prob_p = float(probs[1]) if len(probs) > 1 else 0.33
    prob_t = float(probs[2]) if len(probs) > 2 else 0.34
    
    # 應用softmax確保總和為1
    exp_probs = np.exp([prob_b, prob_p, prob_t])
    total = np.sum(exp_probs)
    
    return {
        'probB': float(exp_probs[0] / total),
        'probP': float(exp_probs[1] / total),
        'probT': float(exp_probs[2] / total)
    }

def process_cnn_prediction(prediction):
    """處理CNN預測結果"""
    # CNN輸出處理類似LSTM
    return process_lstm_prediction(prediction)

# 處理不同模型的輸入格式
def prepare_input_data(history, model_type):
    """準備模型輸入數據"""
    if not history:
        # 如果沒有歷史數據，返回默認值
        if model_type in ['xgb', 'rf']:
            return xgb.DMatrix(np.array([[0.33, 0.33, 0.34, 0, 0, 0, 0, 0, 0]]))
        else:
            return np.array([[[0.0, 0.0, 0.0]]])
    
    history = history[-100:]  # 只使用最近100條記錄
    
    if model_type == 'xgb':
        features = extract_features(history)
        return xgb.DMatrix(np.array([features]))
    
    elif model_type == 'rf':
        features = extract_features(history)
        return np.array([features])
    
    elif model_type == 'lstm':
        seq = sequence_to_lstm_input(history, time_steps=10)
        return seq.reshape(1, seq.shape[0], seq.shape[1])
    
    elif model_type == 'cnn':
        seq = sequence_to_cnn_input(history, length=20)
        return seq.reshape(1, seq.shape[0], seq.shape[1], 1)
    
    return None

# API路由 - 獲取預測
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        history = data.get('history', [])
        model_type = data.get('model_type', 'xgb')
        
        # 檢查快取
        cache_key = f"{model_type}_{'_'.join(history[-10:])}"
        if cache_key in prediction_cache:
            cached = prediction_cache[cache_key]
            if datetime.now() < cached['expiry']:
                return jsonify(cached['prediction'])
        
        # 準備輸入數據
        input_data = prepare_input_data(history, model_type)
        
        if input_data is None:
            return jsonify({'error': '無法準備輸入數據'})
        
        # 根據模型類型進行預測
        result = None
        if model_type == 'xgb' and 'xgb' in models:
            prediction = models['xgb'].predict(input_data)
            result = process_xgb_prediction(prediction)
        
        elif model_type == 'rf' and 'rf' in models:
            prediction = models['rf'].predict_proba(input_data)
            result = process_rf_prediction(prediction)
        
        elif model_type == 'lstm' and 'lstm' in models:
            prediction = models['lstm'].predict(input_data)
            result = process_lstm_prediction(prediction)
        
        elif model_type == 'cnn' and 'cnn' in models:
            prediction = models['cnn'].predict(input_data)
            result = process_cnn_prediction(prediction)
        
        else:
            return jsonify({'error': '模型未找到或未載入'})
        
        # 儲存到快取 (5分鐘過期)
        prediction_cache[cache_key] = {
            'prediction': result,
            'expiry': datetime.now() + timedelta(minutes=5)
        }
        
        return jsonify(result)
        
    except Exception as e:
        print(f"預測錯誤: {str(e)}")
        return jsonify({'error': str(e)})

# 健康檢查路由
@app.route('/health', methods=['GET'])
def health_check():
    status = {
        'status': 'healthy', 
        'models_loaded': list(models.keys()),
        'timestamp': datetime.now().isoformat()
    }
    return jsonify(status)

# 測試路由
@app.route('/test', methods=['GET'])
def test_predict():
    """測試預測功能的簡單接口"""
    test_history = ['B', 'P', 'B', 'P', 'B', 'P', 'B', 'P']
    try:
        result = {}
        for model_type in ['xgb', 'rf', 'lstm', 'cnn']:
            if model_type in models:
                input_data = prepare_input_data(test_history, model_type)
                if model_type == 'xgb':
                    prediction = models['xgb'].predict(input_data)
                    result[model_type] = process_xgb_prediction(prediction)
                elif model_type == 'rf':
                    prediction = models['rf'].predict_proba(input_data)
                    result[model_type] = process_rf_prediction(prediction)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    print("正在載入模型...")
    load_models()
    print("啟動Flask伺服器...")
    app.run(host='0.0.0.0', port=5000, debug=True)