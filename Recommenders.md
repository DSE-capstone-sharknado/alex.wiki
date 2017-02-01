## Rating Function

$$
\hat{r}(user,item)=rating
$$

## Cost Function

$$
MSE=\frac{\sum_t{[\hat{r}(user,item) - r(user,item)]^2}}{T}
$$

So we want to minimize this cost function:
$$
argmin_\theta \sum_{(u,i)\in{train}}{[\hat{r}(u,i) - r(u,i)]^2}
$$


## Latent Factor Model:

$$
\hat{r}(u,i)=p_u^Tq_i
$$

where $q_i$ is a vector associated w/ each item $i$ and $p_u$ is a vector associated w/ each user $u$.  $p$ and $q$ are the parameters we want to optimize, so we can update our cost function w/ a regularized term:
$$
argmin_{p,q} \sum_{(u,i)\in{train}}{[\hat{r}(u,i) - r(u,i)]^2} + \lambda(||p_u||^2 +||q_i||^2)
$$
Train the model w/ GD to get the parameters:
$$
p_u \leftarrow p_u + \eta(q_i-\lambda p_u)\\
q_i \leftarrow q_i + \eta(p_u-\lambda q_i)\\
$$
It is also common to add $\beta_u$ and $\beta_i$ bias terms to the cost function to offset average ratings.