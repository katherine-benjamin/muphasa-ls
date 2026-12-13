#ifndef MPH_MATRIX_INCLUDED
#define MPH_MATRIX_INCLUDED

#include <stdexcept>

#include "signatureColumn.h"

struct Matrix : std::vector<SignatureColumn>{
    /** Encodes a matrix as a list of columns represented as lazy heaps. **/
    
    std::string to_string(){
        std::string output;
        hash_map<size_t, hash_set<size_t>> h_matrix;
        size_t max_row = 0;
        for(size_t column_nr = 0; column_nr < this->size(); column_nr++){
            for(auto& entry : this->at(column_nr)){
                size_t row_nr = entry;
                if(h_matrix.find(row_nr) == h_matrix.end()){
                    h_matrix[row_nr] = hash_set<size_t>();
                }
                if(h_matrix[row_nr].find(column_nr) != h_matrix[row_nr].end()){
                    h_matrix[row_nr].erase(column_nr);
                }else{
                    h_matrix[row_nr].insert(column_nr);
                }
                if(row_nr > max_row){
                    max_row = row_nr;
                }
            }
        }
        for(size_t row_nr=0; row_nr <= max_row; row_nr++){
            if(h_matrix.find(row_nr) == h_matrix.end()){
                for(size_t i=0; i<this->size(); i++){
                    output += "0 ";
                }
                output += "\n";
            }else{
                for(size_t i=0; i<this->size(); i++){
                    if(h_matrix[row_nr].find(i) == h_matrix[row_nr].end()){
                        output += "0 ";
                    }else{
                        output += "1 ";
                    }
                }
                output += "\n";
            }
        }
        return output;
    }
    
    void print(){
        std::cout << to_string();
    }
    
};
















#endif // MPH_MATRIX_INCLUDED
