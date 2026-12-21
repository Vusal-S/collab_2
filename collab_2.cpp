#include <iostream>
#include <algorithm>
#include <fstream>
#include <vector>
#include <cmath>
#include <random>
#include <ctime>

using namespace std;

double ETA = 5.e-3;//шаг обучения

double act(double f)	{return tanh(f);}
double d_act(double f)	{return (1 - f*f);}
//double act(double f)	{return (f > 0 ? f : 0.01*f);}
//double d_act(double f)	{return (f > 0 ? 1 : 0.01);}

double d_loss(double f, double y)	{return 2*(f - y);}//производная функции потерь

random_device rd;

class Layer
{
	vector<vector<double>> w;
	vector<double> b;
	vector<double> x;
	vector<double> f;
	bool is_last;

	public:
	
	Layer(const vector<vector<double>> &w, const vector<double> &b, bool is_last = 0) : w(w), b(b), is_last(is_last) {} //конструктор если уже известны весовые коэфициенты и вектор смешения, в основном нужен при валидации
	Layer(bool is_last = 0) : is_last(is_last) {}

	vector<double> Forward(const vector<double> &f_past)
	{// ход вперед
		f.resize(b.size(), 0.0);
		x = f_past;
		
		// вычисление линейных функций
		for (unsigned k = 0; k < b.size(); k++)
		{
			f[k] = b[k];

			for (unsigned n = 0; n < x.size(); n++)
				f[k] += w[k][n] * x[n];

			if (!is_last)	f[k] = act(f[k]);
		}
		return f;
	}
	
	void Backward(vector<double> &delta)
	{// ход назад
		vector<double> d(x.size(), 0.0);
		
		if (!is_last)
			for (unsigned j = 0; j < f.size(); j++)
				delta[j] *= d_act(f[j]);
		
		// вычисление дельта для левого слоя
		for (unsigned i = 0; i < x.size(); i++)
			for (unsigned j = 0; j < f.size(); j++)
				d[i] += delta[j] * w[j][i];
		
		// обновление вектора смешения и весовых коэфициентов
		for (unsigned j = 0; j < f.size(); j++)
		{
			b[j] -= ETA * delta[j];
			for (unsigned i = 0; i < x.size(); i++)
				w[j][i] -= ETA * delta[j] * x[i];
		}
		delta = d; // обновление дельта
	}

	friend class Net;
	friend istream &operator>>(istream &in, class Net &n);

	friend ostream &operator<<(ostream &out, const Layer &l)
	{
		int current=l.b.size(), past=0;
		if(current>0) past=l.w[0].size();

		out<<current<<" "<<past<<endl;
		for(int i=0; i<current; i++)
		{
			for(int j=0; j<past; j++)
				out<<l.w[i][j]<<" ";
			out<<endl;
		}

		for(int i=0; i<current; i++)
			out<<l.b[i]<<" ";
		out<<endl;

		return out;
	}

	friend istream &operator>>(istream &in, 
Layer &l)
	{
		int current, past;
		in>>current>>past;

		l.w.resize(current);
		for(int i=0; i<current; i++)
		{
			l.w[i].resize(past);
			for(int j=0; j<past; j++)
				in>>l.w[i][j];
		}

		l.b.resize(current);
		for(int i=0; i<current; i++)
			in>>l.b[i];

		return in;
	}
};
// current - количество нейронов на текущем слое, past - на прошлом слое, is_last является ли он последним слоем сети; нужен для генерации вектора смешения и весовых коэфициентов
Layer generate_layer(int current, int past, bool is_last = 0)
{
	static mt19937 gen(rd());
	uniform_real_distribution<double> dist(-0.3, 0.3);

	vector<vector<double>> w(current, vector<double>(past));
	vector<double> b(current, 0.0);

	for(int i=0; i<current; i++)
		for(int j=0; j<past; j++)
			w[i][j]=dist(gen);

	return Layer(w, b, is_last);
}

class Net
{
	vector<Layer> layers;

	public:
  
	Net(const vector<int> &mas = {})
	{// mas хранит сколько нейронов на слоях, кроме выходного слоя там 1 нейрон
		if (mas.empty())
			layers.push_back(generate_layer(1, 1, 1));
		else
		{
			layers.push_back(generate_layer(mas[0], 1));
			for(unsigned i = 1; i< mas.size(); i++)
				layers.push_back(generate_layer(mas[i], mas[i-1]));

			layers.push_back(generate_layer(1, mas[mas.size() - 1], 1));
		}
	}
	
	double mse(vector<double> x, vector<double> y)
	{
		if(x.size()==0) return 0.0;
		double total_loss=0.0;
		for(size_t i=0; i<x.size(); i++)
		{
			double pred=Forward(x[i]);
			total_loss+=(pred-y[i])*(pred-y[i]);
		}
		return total_loss/x.size();
	}
	
	double loss(const vector<double> &x, const vector<double> &y)
	{
		if(x.size()==0) return 0.0;
		double temp_loss=0.0, max_loss;
		
		double pred=Forward(x[0]);
		max_loss=fabs(pred-y[0]);
		
		for(size_t i=1; i<x.size(); i++)
		{
			pred=Forward(x[i]);
			temp_loss=fabs(pred-y[i]);
			
			if (max_loss < temp_loss)
				max_loss = temp_loss;
		}
		return max_loss;
	}

	void TrainEpoch(const vector<double> &x, const vector<double> &y, int epochs, int shag=50)
	{
		mt19937 g(rd());
		vector<size_t> index(x.size(), 0);
		for (size_t i = 0; i < index.size(); i++)
			index[i] = i;
			
		ofstream fl("loss.txt");
		if(!fl) exit(1);
			
		for(int epoch=1; epoch<=epochs; epoch++)
		{
			shuffle(index.begin(), index.end(), g);
			for(auto idx : index)
				Train(x[idx], y[idx]);

			if(epoch%shag==0 || epoch==1 || epoch==epochs)
				fl<<epoch<<" "<<loss(x,y)<<endl;
		}
		
		fl.close();
	}

	double Forward(double x_start)
	{//ход вперед
		vector<double> fi;

		fi = layers[0].Forward({x_start});
		for (unsigned i = 1; i < layers.size(); i++)
			fi = layers[i].Forward(fi);

		return fi[0];
	}
	
	void Train(double x, double y)
	{//один шаг
		double f0 = Forward(x);//обновляем значения f и х
		vector<double> delta;
		
		delta.push_back(d_loss(f0, y));
		for (int i = layers.size() - 1; i >= 0; i--)
			layers[i].Backward(delta);
	}
	
	friend ostream &operator<<(ostream &out, const Net &n)
	{
		out<<ETA<<endl;
		out<<n.layers.size()<<endl;

		for(auto &layer : n.layers)
			out<<layer;

		return out;
	}

	friend istream &operator>>(istream &in, Net &n)
	{
		int num_layers;
		in>>ETA>>num_layers;
		
		n.layers.clear(); //конструктор в Net создает один слой по умолчанию (1->1) и тогда в layers будет 2 слоя с is_last = 1
		n.layers.resize(num_layers);
		for(int i=0; i<num_layers; i++)
			in>>n.layers[i];

		if (!n.layers.empty()) n.layers.back().is_last=true;

		return in;
	}
};

int main()
{
	clock_t start=clock();
	
	double a=0, b=2.0*M_PI;
	int points=100000;
	
	vector<double> x_train, y_train, x_val, y_val;
	for(int i=0; i<points; i++)
	{
		double x=a+(b-a)*i/(points-1);
		x_train.push_back((x-a)/(b-a));
		y_train.push_back(sin(x));
	}
	
	mt19937 gen(rd());
	uniform_real_distribution<double> dist(a,b);
	
	for(int i=0; i<points; i++)
	{
		double x=dist(gen);
		x_val.push_back((x-a)/(b-a)); //нормирование от 0 до 1
		y_val.push_back(sin(x));
	}
	
	string act_name="tanh";
	
	vector<int> layers={16, 16, 16};
	
	int epochs=2000;
	
	Net net(layers);
	net.TrainEpoch(x_train, y_train, epochs, 200);
	
	double max_err=net.loss(x_val, y_val);
	double val_mse = net.mse(x_val, y_val);
	
	ofstream fout("net_save.txt"); 
	if(!fout) return 1;
	fout<<a<<" "<<b<<" "<<max_err<<endl;
	fout<<net;
	
	Net load_net;
	double load_a, load_b, load_loss;
	
	fout.close();
	ifstream fin("net_save.txt"); 
	if(!fin) return 1;
	
	fin>>load_a>>load_b>>load_loss;
	fin>>load_net;
	
	fin.close();
	
	ofstream fsin("sin_approx.txt"); 
	if(!fsin) return 1;

	for(int i=0; i<points; i++)
	{
		double x=load_a+(load_b-load_a)*i/(points-1);
		fsin<<x<<" "<<sin(x)<<" "<<load_net.Forward((x-load_a)/(load_b-load_a))<<endl;
	}
	
	clock_t end=clock();
	
	double time=(double)(end-start)/CLOCKS_PER_SEC;
	
	ofstream info("info.txt");
	if(!info) return 1;
	
	info<<"Act:"<<act_name;
	info<<"  Layers:";
	
	info<<"{";
	for(size_t i=0; i<layers.size(); i++)
	{
		if(i>0) info<<", ";
		info<<layers[i];
	}
	info<<"}";
	
	info<<"  Epochs:"<<epochs;
	info<<"  Points:"<<points;
	info<<"  Time:"<<time;
	info<<"  Max err:"<<max_err;
	info<<"  MSE err:"<<val_mse;
	
	info.close();
	fsin.close();
	return 0;
}
