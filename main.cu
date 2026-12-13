#include <cstdlib>
#include <cmath>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <sstream>

#define NUM_PARTICLES 512
#define PARTICLE_MASS 1
#define dt 0.0001
#define Lx 1
#define Ly 1
#define h 0.1
#define g 9.8
#define viscocity 1
#define rest_density 1 // this is \rho_0
#define tension_coefficient 1 // This is \sigma

struct Particles {
	float2 *velo;
	float2 *posn;
};

std::string format_integer(int n) {
	std::ostringstream ss;
	ss << std::setw(3) << std::setfill('0') << n;
	return ss.str();
}

__device__
void perform_boundary_corrections(Particles particles, int i) {
		particles.velo[i].x *= particles.posn[i].x > 0 ? 1.f : -1.f;
		particles.posn[i].x = fmaxf(0.f, particles.posn[i].x);
		particles.velo[i].x *= particles.posn[i].x < Lx ? 1.f : -1.f;
		particles.posn[i].x = fminf(Lx, particles.posn[i].x);
		particles.velo[i].y *= particles.posn[i].y > 0 ? 1.f : -1.f;
		particles.posn[i].y = fmaxf(0.f, particles.posn[i].y);
}

__global__ 
void compute_density_field(Particles particles, float *density_field) {
	int i = threadIdx.x + blockDim.x * blockIdx.x;

	if (i < NUM_PARTICLES) {
		float current_particle_x = particles.posn[i].x;
		float current_particle_y = particles.posn[i].y;

		density_field[i] = 0;

		for (int particle_index = 1; particle_index < NUM_PARTICLES; particle_index++) {
			int j = (particle_index + i) % NUM_PARTICLES;
			float particle_x = particles.posn[j].x;
			float particle_y = particles.posn[j].y;
			float r_squared = powf(current_particle_x - particle_x, 2) + powf(current_particle_y - particle_y, 2);
			density_field[i] += r_squared > h * h ? 0 : 4 / (M_PI * powf(h, 8)) * powf(h * h - r_squared, 3);
		}
	}
}

__global__ 
void compute_force_density_field(Particles particles, float2 *force_density_field, float *density_field) {
	int i = threadIdx.x + blockDim.x * blockIdx.x;

	if (i < NUM_PARTICLES) {
		float current_particle_x = particles.posn[i].x;
		float current_particle_y = particles.posn[i].y;
		float current_particle_velo_x = particles.velo[i].x;
		float current_particle_velo_y = particles.velo[i].y;

		force_density_field[i].x = 0;
		force_density_field[i].y = 0;
		float reference_density = 5 * 512;
		float k = 0.1;
		
		float p_i = k * (density_field[i] - reference_density);
		
		for (int particle_index = 1; particle_index < NUM_PARTICLES; particle_index++) {
			int j = (particle_index + i) % NUM_PARTICLES;
			float particle_x = particles.posn[j].x;
			float particle_y = particles.posn[j].y;
			float particle_velo_x = particles.velo[j].x;
			float particle_velo_y = particles.velo[j].y;
			float r = sqrt(powf(current_particle_x - particle_x, 2) + powf(current_particle_y - particle_y, 2));

			// pressure term
			float W_spiky_x = r > h ? 0 : -45 / (M_PI * powf(h, 6)) * powf((h - r), 2) * (current_particle_x - particle_x)/r;
			float W_spiky_y = r > h ? 0 : -45 / (M_PI * powf(h, 6)) * powf((h - r), 2) * (current_particle_y - particle_y)/r;
			float p_j = k * (density_field[j] - reference_density);
			float thing_in_front_of_grad_that_i_will_name_better = -(p_i + p_j) / (2 * density_field[j]);
			
			force_density_field[i].x += thing_in_front_of_grad_that_i_will_name_better * W_spiky_x;
			force_density_field[i].y += thing_in_front_of_grad_that_i_will_name_better * W_spiky_y;


			// viscocity term
			float laplacian_W = r > h ? 0 : 45 / (M_PI * powf(h, 6)) * (h - r);
			force_density_field[i].x += (viscocity * (particle_velo_x - current_particle_velo_x) / (density_field[j])) * laplacian_W;
			force_density_field[i].y += (viscocity * (particle_velo_y - current_particle_velo_y) / (density_field[j])) * laplacian_W;

			// Surface Tension
			// float W_poly6_x = h > r ? 0 : -945 / (32 * M_PI * pow(h, 9)) * particle_x * pow((h*h - r*r), 2);
			// float W_poly6_y = h > r ? 0 : -945 / (32 * M_PI * pow(h, 9)) * particle_y * pow((h*h - r*r), 2);
			//
			// float W_poly_6_laplacian = -945 / (16 * M_PI * pow(h, 9)) * (h*h - r*r) * (h * h -  3 * r * r);
			//
			// float n_x = W_poly6_x / density_field[j];
			// float n_y = W_poly6_y / density_field[j];
			//
			// float n_norm = sqrt(n_x*n_x + n_y*n_y);
			// float kappa = - (W_poly_6_laplacian / density_field[j]) * (1 / n_norm);
			//
			// force_density_field[i].x += tension_coefficient * kappa * n_x;
			// force_density_field[i].y += tension_coefficient * kappa * n_y;
		}
	}
}

__global__
void compute_first_step(Particles particles) {
	// For the first step, we step forward position by 1/2, in order to get the offset required for leapfrogging
	int i = threadIdx.x + blockDim.x * blockIdx.x;

	if (i < NUM_PARTICLES) {
		// x^{1/2} = x^{0} + 0.5 * dt * v^{0}
		particles.posn[i].x += 0.5 * dt * particles.velo[i].x;
		particles.posn[i].y += 0.5 * dt * particles.velo[i].y;

		// If we are outside the boundary reflect!glob
		perform_boundary_corrections(particles, i);
	}
}

__global__
void compute_step(Particles particles, float2 *fi, float *density_field) {
	// For the first step, we step forward position by 1/2, in order to get the offset
	int i = threadIdx.x + blockDim.x * blockIdx.x;
	if (i < NUM_PARTICLES) {
		// Include gravity

		particles.velo[i].x += dt * (fi[i].x / density_field[i]);
		particles.velo[i].y += dt * (fi[i].y / density_field[i] - g);
		particles.posn[i].x += dt * particles.velo[i].x;
		particles.posn[i].y += dt * particles.velo[i].y;

		// If we are outside the boundary reflect!
		perform_boundary_corrections(particles, i);
	}
}

int main() {
	std::cout << "Welcome to Daniel's 2D-SPH simulator" << std::endl;
	int size_vector = NUM_PARTICLES * sizeof(float2);
	int size_scalar = NUM_PARTICLES * sizeof(float);

	Particles particles_cpu {
		(float2 *) malloc(size_vector),
		(float2 *) malloc(size_vector)
	};

	float x_posn = 0.03;
	float y_posn = 0.03; 

	// Put particles in a rectangle
	for (int i = 0; i < NUM_PARTICLES; i++) {
		particles_cpu.velo[i].x = 0;
		particles_cpu.velo[i].y = 0;
		particles_cpu.posn[i].x = x_posn;
		particles_cpu.posn[i].y = y_posn;
		x_posn += 0.03;
		if ((i + 1) % 30 == 0) {
			x_posn = 0.03;
			y_posn += 0.03;
		}
	}

	// Put particles on the gpu
	Particles particles_gpu;
	cudaMalloc(&particles_gpu.posn, size_vector);
	cudaMalloc(&particles_gpu.velo, size_vector);
	cudaMemcpy(particles_gpu.posn, particles_cpu.posn, size_vector, cudaMemcpyKind::cudaMemcpyHostToDevice);
	cudaMemcpy(particles_gpu.velo, particles_cpu.velo, size_vector, cudaMemcpyKind::cudaMemcpyHostToDevice);

	float2 *force_density_field;
	float *density_field;
	cudaMalloc(&force_density_field, size_vector);
	cudaMalloc(&density_field, size_scalar);

	// Compute first half step
	compute_first_step<<<ceil(NUM_PARTICLES/256.0), 256>>>(particles_gpu);

	int num_steps = 1000;
	for (int steps = 0; steps < num_steps; steps++) {
		// Do stuff
		compute_density_field<<<ceil(NUM_PARTICLES/256.0), 256>>>(particles_gpu, density_field);
		compute_force_density_field<<<ceil(NUM_PARTICLES/256.0), 256>>>(particles_gpu, force_density_field, density_field);
		compute_step<<<ceil(NUM_PARTICLES/256.0), 256>>>(particles_gpu, force_density_field, density_field);

		if (steps % 10 == 0) {
			// Copy partices back to CPU 
			cudaMemcpy(particles_cpu.posn, particles_gpu.posn, size_vector, cudaMemcpyKind::cudaMemcpyDeviceToHost);
			cudaMemcpy(particles_cpu.velo, particles_gpu.velo, size_vector, cudaMemcpyKind::cudaMemcpyDeviceToHost);

			// Output particles position
			std::ofstream f("data" + format_integer(steps / 10) + ".bin", std::ios::binary);
			f.write(reinterpret_cast<const char *>(particles_cpu.posn), NUM_PARTICLES * sizeof(float2));

			if (steps % 100 == 0) {
				std::cout << "Done step " << steps / 10 << std::endl;
			}
		}
	}

	free(particles_cpu.posn);
	free(particles_cpu.velo);

	// Free cuda memory 
	cudaFree(&particles_gpu.velo);
	cudaFree(&particles_gpu.posn);
	cudaFree(&force_density_field);
	cudaFree(&density_field);
}
