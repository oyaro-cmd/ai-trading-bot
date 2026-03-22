class RiskManager:
    def __init__(self, config):
        cfg                 = config['risk']
        self.balance        = cfg['account_balance']
        self.risk_pct       = cfg['risk_per_trade']
        self.min_confidence = cfg['min_confidence']

    def position_size(self, entry: float, stop_loss: float) -> float:
        risk_amount  = self.balance * self.risk_pct
        pips_at_risk = abs(entry - stop_loss)
        if pips_at_risk == 0:
            return 0
        return round(risk_amount / pips_at_risk, 6)

    def should_trade(self, confidence: float) -> bool:
        return confidence >= self.min_confidence

    def stop_loss(self, entry: float, atr: float, direction: int) -> float:
        return entry - (1.5 * atr * direction)

    def take_profit(self, entry: float, atr: float, direction: int) -> float:
        return entry + (3.0 * atr * direction)
