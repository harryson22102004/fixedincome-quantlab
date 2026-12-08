-- PostgreSQL research storage schema. Rates use decimal annual units.
CREATE TABLE yield_observations (
    observation_date DATE NOT NULL,
    tenor_years NUMERIC(8,3) NOT NULL,
    yield_decimal NUMERIC(12,8) NOT NULL,
    source TEXT NOT NULL,
    PRIMARY KEY (observation_date, tenor_years, source),
    CHECK (tenor_years > 0),
    CHECK (yield_decimal > -1)
);
CREATE TABLE signal_observations (
    observation_date DATE NOT NULL,
    instrument TEXT NOT NULL,
    signal_name TEXT NOT NULL,
    signal_value DOUBLE PRECISION NOT NULL,
    model_version TEXT NOT NULL,
    PRIMARY KEY (observation_date, instrument, signal_name, model_version)
);
CREATE TABLE backtest_returns (
    observation_date DATE NOT NULL,
    strategy_name TEXT NOT NULL,
    gross_return DOUBLE PRECISION NOT NULL,
    transaction_cost DOUBLE PRECISION NOT NULL,
    net_return DOUBLE PRECISION NOT NULL,
    benchmark_return DOUBLE PRECISION,
    turnover DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (observation_date, strategy_name)
);
CREATE INDEX idx_yield_obs_date ON yield_observations(observation_date);
CREATE INDEX idx_backtest_date_strategy ON backtest_returns(observation_date, strategy_name);
