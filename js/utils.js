const COLORS = ['#38bdf8', '#f43f5e', '#22c55e', '#f59e0b', '#a855f7', '#ec4899', '#14b8a6', '#eab308'];

function randNormal(mean = 0, std = 1) {
  let u = 1 - Math.random();
  let v = Math.random();
  return mean + std * Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

function sigmoid(value) {
  if (value >= 0) {
    const exp = Math.exp(-value);
    return 1 / (1 + exp);
  }
  const exp = Math.exp(value);
  return exp / (1 + exp);
}

const TENNIS_DATA = [
  { outlook: 'Sunny', temperature: 29.4, humidity: 'High', wind: 'Weak', tennis: 0 },
  { outlook: 'Sunny', temperature: 26.6, humidity: 'High', wind: 'Strong', tennis: 0 },
  { outlook: 'Overcast', temperature: 28.3, humidity: 'High', wind: 'Weak', tennis: 1 },
  { outlook: 'Rain', temperature: 21.1, humidity: 'High', wind: 'Weak', tennis: 1 },
  { outlook: 'Rain', temperature: 20.0, humidity: 'Normal', wind: 'Weak', tennis: 1 },
  { outlook: 'Rain', temperature: 18.3, humidity: 'Normal', wind: 'Strong', tennis: 0 },
  { outlook: 'Overcast', temperature: 17.7, humidity: 'Normal', wind: 'Strong', tennis: 1 },
  { outlook: 'Sunny', temperature: 22.2, humidity: 'High', wind: 'Weak', tennis: 0 },
  { outlook: 'Sunny', temperature: 20.6, humidity: 'Normal', wind: 'Weak', tennis: 1 },
  { outlook: 'Rain', temperature: 23.9, humidity: 'Normal', wind: 'Weak', tennis: 1 },
  { outlook: 'Sunny', temperature: 23.9, humidity: 'Normal', wind: 'Strong', tennis: 1 },
  { outlook: 'Overcast', temperature: 22.2, humidity: 'High', wind: 'Strong', tennis: 1 },
  { outlook: 'Overcast', temperature: 27.2, humidity: 'Normal', wind: 'Weak', tennis: 1 },
  { outlook: 'Rain', temperature: 21.7, humidity: 'High', wind: 'Strong', tennis: 0 }
];
