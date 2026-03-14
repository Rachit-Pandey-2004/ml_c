// Single neuron model to predict multiple
#include <stdint.h>
#include <stdlib.h>
#include<stdio.h>
#include<time.h>

float training_set[][2]={
    {0,0},
    {1,4},
    {2,8},
    {3,12},
    {4,16},
    {5,20},
    {6,24},
    {7,28},
    {8,32},
    {9,36},
    {10,40}
};
#define data_size (sizeof(training_set)/sizeof(training_set[0]))

float randFloat(void);
unsigned int random_seed(void);
float cost(float w,float bias);
float model_accuracy(float w, float bias);
int main(){
    //  y =x*w
    // where x is input, w is some sort of number
    // w is a parameter of our model
    float rf = randFloat();
    float w = rf*10.0f;
    float bias = rf*5.0f;
    // The learning rate is a crucial hyperparameter that controls the size of steps a neural network takes during gradient descent to minimize loss, 
    // determining how fast or slowly the model updates its weights
    float learning_rate = 1e-3;

    float esp = 1e-3; //small epsilon value e^-3 to gently shift the parameter to see the performance of the model
    
    
    printf("\n%f\n",cost(w,bias));

    //  now lets find the minimum cost so use infinite derivate though for lerning purpose we'll use finite derivative
    // finite derivatives is used for approximation of derivatives 
    
    for(int i=0;i<10000;i++){
        float dcost_w = (cost(w+esp,bias)-cost(w,bias))/esp;
        float dcost_bias = (cost(w,bias+esp)-cost( w, bias))/esp;
        w-=learning_rate*dcost_w;
        bias-=learning_rate*dcost_bias;
        // printf("\n%f\n",cost(w,bias));
    }
    printf("Our weight would be w = %f and bias = %f\n",w,bias);
    
    for(int i=0;i<data_size;i++){
        printf("%f - %f\n",training_set[i][0]*w+bias,training_set[i][1]);
    }
    printf("\nModel Accuracy is %f %%\n",model_accuracy( w, bias)*100);
    return 0;
}

float model_accuracy(float w, float bias){
    /*
    R Square coefficient of determination
    R^2 = 1 - (SS_res/SS_tot)
    SS_res  = residual sum of square
            = Summation ( y_pred - y_true )^2
    SS_tot = total variance
           = Summation(y_true - y_mean)^2
    */
    float y_mean=0.0f;
    for(int i=0;i<data_size;i++){
        y_mean=training_set[i][1];
    }
    float SS_res=0.0f,SS_tot=0.0f;
    float y_pred=0.0f,y_true=0.0f;
    for(int i=0;i<data_size;i++){
        y_pred=w*training_set[i][0]+bias;
        y_true=training_set[i][1];
        SS_res+=(y_pred-y_true)*(y_pred-y_true);
        SS_tot+=(y_true-y_mean)*(y_true-y_mean);
    }
    return 1-(SS_res/SS_tot);
}
float cost(float w,float bias){
        //  we want the value of parameter such that we reach our goal
    // printf("Our w is %f\n",w);
    float x,y,distance,result=0.0f;
    for (int i = 0;i<data_size;i++){
        x=training_set[i][0];
        y=w*x + bias;
        // printf("actual: %f and expected: %f\n",y,training_set[i][1]);
        // now we need to calculate the distance between the actual data and expected data to know the error..
        distance = y - training_set[i][1];
        // now we are accumulating, amplifying the error and making the value absolute;
        result += distance*distance;
    }
    // greater the value of result the worst is the performance
    // closer to 0 is the best performance
    // if the result is 0 the model might be overfitted, which mean the model works on the training set perfectly and outside the training set it dosen't work
    // this overfitting can be seen as that all edge cases are not evaluated during the training, i.e the edge case are not present in the training set

    // printf("%f\n",result/(float)data_size);
    return (result/(float)data_size);
}
unsigned int random_seed(void){
    struct timespec ts;

    #ifdef __STDC_LIB_EXT1__
    // c11 standard
    int status = timespec_get(&ts, TIME_UTC);
    #else
    // it's for old unix system and we know to call it unix it should follow two standards and one of it is POSIX standard
    int status = clock_gettime(CLOCK_REALTIME, &ts);
    #endif

    if(status==0){
        printf("Time (seconds.nanoseconds): %jd.%.9ld\n", (intmax_t)ts.tv_sec, ts.tv_nsec);
        return (unsigned int)(ts.tv_sec ^ ts.tv_nsec);
    }
    return time(0);
}
float randFloat(void){
    //changing the seed everytime
    srand(random_seed());
    printf("\n%ld\n",time(0));
    return (float)rand()/(float)RAND_MAX;
}