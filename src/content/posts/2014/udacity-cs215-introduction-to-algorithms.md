---
title: "Udacity CS215: Introduction to Algorithms"
description: "Notes on Udacity's CS215 after finishing Lesson 1: the topics of all seven lessons, and naive, recursive and Russian peasant multiplication written in Java."
date: 2014-12-18T03:59:00Z
topic: reading
cover:
  idea: "The quickest route to Kevin Bacon"
  motif: graph
tags: ["Computer Science", "Udacity", "graph algorithms", "Java", "Russian peasant multiplication"]
---

For the past two months, I was learning Data structures and Algorithms. I'm almost at end of my learning process.

**Topics, which I completed till date (Dec 17,2014).**

1. Arrays
2. String
3. LinkedList
4. Trees
5. Priority Queue & Heaps
6. Searching Algorithms
7. Sorting Algorithms
8. Recursion

Still I have to complete **Graphs** part. After doing a lot of research, I found that **Udacity's 215 ([Intro to Algorithms](https://www.udacity.com/course/cs215))** is one of the best resource to learn Graph Algorithms.

**Topics covered in this course :**

Lesson 1: A Social Network Magic Trick

- Eulerian Path
- Correctness of Naïve
- Russian Peasants Algorithm
- Measuring Time
- Steps for Naive, Steps for Russian
- Divide and Conquer

Lesson 2: Growth Rates in Social Networks

- Chain, Ring and Grid Networks
- Big Theta
- Planar Graphs
- Nodes, Edges, Regions
- Growth Rate of Edges in Planar Graph
- Hypercube
- Randomly Generated Graphs
- N Squared
- Tangled Hypercube

Lesson 3: Basic Graph Algorithms

- Properties of Social Networks
- Clustering Coefficient
- Connected Components
- Running Time of Connected Components
- Checking Pairwise Connectivity
- Pairwise Shortest Path
- Depth vs. Breadth First Search
- Recursion Replacement
- Marvel “Social” Network
- Finding Bridge Edges

Lesson 4: It’s Who You Know

- Degree Centrality
- Top K Via Partitioning
- Three Partitioning Cases
- Properties of a Heap
- Patch Up a Heap
- Down Heapify
- Heap Sort

Lesson 5: Strong and Weak Bonds

- Make a Tree
- Strength of Connections
- Weighted Social Networks
- How to Find the Shortest Path
- Dijkstra’s Shortest Path Algorithm
- Floyd-Warshall Intro
- Randomizing Clustering Coefficient
- Bounds on the Estimate

Lesson 6: Hardness of Network Problems

- Tetristan
- Exponential Running Time
- Degrees of Hardness
- Reduction: Long and Simple Path
- Polynomial Time Decidable Problems
- Non-deterministic Polynomial Time Decidable Problem
- Clique Problem in NP
- Find the Strangers
- Graph Coloring is NP-Complete

Lesson 7: Review and Application

- Objective: Become familiar with Algorithm Analysis.
- Objective: Use mathematical tools to analyze how things are connected.
- Objective: Find the quickest route to Kevin Bacon.
- Objective: Learn to keep track of your Best Friends using heaps.
- Objective: Work with Social Networks that have edge weights.
- Objective: Explore what it means for a Social Network problem to be "harder" than other.

* Interview with Peter Winker (Professor, Dartmouth College) on Names and Boxes Problem && Puzzles and Algorithms
* Interview with Tina Eliassi-Rad (Professor, Rutgers University) on Statistical Measures in Network && Social Networks in Security and Protests
* Interview with Andrew Goldberg (Principal Researcher, Microsoft Research) on Practical Algorithms
* Interview with Vukosi Marivate (Graduate Student, Rutgers University) on Social Algorithms
* Interview with Duncan Watts (Principal Researcher, Microsoft) on Pathway That Can Use Two Nodes
* Intro to Graph Search Animation

Today I've completed Lesson 1. I took 3 hours for course content and 1 hour for solving the practice question. This course is pretty neat. I learned about Eulerian Path, Naive approach for multiplication, Russian approach for multiplication, Eulerian tour, correctness and time complexity analysis.

The Instructor uses python language for solving problems. Since I took Programming foundations with Python course, its some what easy for me to understand and go through the code. I feel I'm comfortable with Java than Python, So I solved the problem sets in Java.

I've posted the solutions here.

```java
public class MultiplicationNaive {
	private static int count=0;

	public static void main(String[] args) {
		int a =63;
		int b=12;
		//int value= naiveMultiply(a,b);
		//int value=recursiveMultiply(a, b);
		int value=russianMultiply(a,b);
		System.out.println(value);

	}
	private static int naiveMultiply(int x,int y){
		int z=0;
		while(x>0){
			z=z+y;
			x=x-1;
			if(x==20 && y==12)// udacity problem set
				System.out.println(z);
		}
		return z;
	}
	private static int recursiveMultiply(int a,int b){
		if(a==0)
			return 0;
		
		else{
			return b+recursiveMultiply(a-1,b);
			
		}
		
	}
	private static int russianMultiply(int x,int y){
		int z=0;
		while(x>0){
			if(x%2==1){
				z=z+y;
			}
			x=x>>1;
			y=y<<1;
			if(x==7 && z==84)// udacity problem set
				System.out.println(y);
		}
		return z;
		
	}

}
```

[This code on GitHub](https://gist.github.com/arunslb123/da90ab11bf23c63f99d9)
