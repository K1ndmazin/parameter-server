#include <iostream>
#include <utility>
#include <vector>
#include <random>
#include <mutex>
#include <thread>
#include <cmath>
struct DataPoint {
    std::vector<float> features;
    float y;
};
struct Worker {
    std::vector<float> snapshot_weights;
    std::vector<DataPoint> batch;
    std::vector<float> calculate_gradient() const {
    std::vector<float> gradient_vector(snapshot_weights.size());
            for ( const auto& point : batch){
                float prediction = snapshot_weights[snapshot_weights.size() - 1];
            for (size_t j = 0; j < point.features.size(); ++j) {
                prediction += snapshot_weights[j] * point.features[j];
                
                }
                float error = prediction - point.y;
            for (size_t i =0; i < point.features.size(); ++i){
                gradient_vector[i] += 2 * error * point.features[i];
                
                }
            gradient_vector[snapshot_weights.size()-1] += 2 * error;
        }
            for ( auto& entry : gradient_vector){
                entry = entry / batch.size();
        }
        return gradient_vector;

    }
};

class server { 
    private:
    std::vector<float> global_weights;
    mutable std::mutex mtx_;
    float lr = 0.01f;
    public:
    std::vector<float> pull()const {
        std::lock_guard<std::mutex> lock(mtx_);
        return global_weights;
    }
    explicit server(std::vector<float> initial_weights) : global_weights{std::move(initial_weights)} {}

bool push(const std::vector<float>& new_gradients){
        std::lock_guard<std::mutex> lock(mtx_);
        if (global_weights.size() == new_gradients.size()){
            for (size_t index = 0; index < new_gradients.size(); ++index){
                global_weights[index] = global_weights[index] - (lr * new_gradients[index]);
              }
              return true;
        }
        return false;
    }
};


std::vector<float> make_true_weights(size_t num_features, unsigned seed = 7) {
    std::mt19937 engine(seed);
    std::uniform_real_distribution<float> w_dist(-5.0f, 5.0f);

    std::vector<float> weights(num_features + 1);
    for (auto& w : weights) {
        w = w_dist(engine);
    }
    return weights;
}
std::vector<DataPoint> make_data(const std::vector<float>& true_weights, size_t n, unsigned seed) {
    std::mt19937 engine(seed);
    std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);
    std::normal_distribution<float> noise(0.0f, 0.1f);

    size_t num_features = true_weights.size() - 1;
    float b = true_weights[num_features];

    std::vector<DataPoint> data;
    data.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        DataPoint p;
        p.features.resize(num_features);
        float y = b;
        for (size_t j = 0; j < num_features; ++j) {
            p.features[j] = x_dist(engine);
            y += true_weights[j] * p.features[j];
        }
        p.y = y + noise(engine);
        data.push_back(std::move(p));
    }
    return data;
}

int main(){ 
    std::vector<Worker> workers(4); 
    int point_per_worker = 3000;
    int i=0;
    const size_t num_features =1000;
    std::vector<float> true_weights = make_true_weights(num_features);
    std::vector<float> starting_weights(num_features + 1, 0.0f);
    server first_server{std::move(starting_weights)};
    for ( auto& worker : workers){
        worker.batch = make_data(true_weights, point_per_worker, i);
        ++i;
    }
    std::vector<std::thread> threads;
    for (size_t worker_idx=0; worker_idx < workers.size(); ++worker_idx){
        threads.emplace_back([&workers, worker_idx, &first_server]() {
        for (int i = 0; i< 1000; ++i){
            workers[worker_idx].snapshot_weights = first_server.pull();
            first_server.push(workers[worker_idx].calculate_gradient());
            
        }
        
    });
    }
    for (auto& thread :threads){
    thread.join();   
    }
    std::vector<float> final_snapshot = first_server.pull();
    float max_error =0;
    for (size_t index = 0; index < final_snapshot.size(); ++index){
        float error = std::abs(final_snapshot[index] - true_weights[index]);
        if (error > max_error){
            max_error = error;
        }
    }
    std::cout << "max error:" <<  max_error << "\n";
    return 0;
}
